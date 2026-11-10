"""Read high-frequency NEON eddy-covariance (ECTE) HDF5 data.

The module reads only the requested time slice from each HDF5 dataset.  It
keeps sonic and IRGA records separate because their clocks and valid samples
must not be assumed to match.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import h5py
import numpy as np
import pandas as pd


PathLike = str | Path
TimeLike = str | pd.Timestamp

# NEON daily ECTE files store each dataset as one gzip chunk spanning the whole
# day (up to ~41 MB uncompressed). HDF5's default 1 MiB chunk cache cannot hold
# it, so every element read in lower_bound_time() would decompress the full day
# again. A cache that fits one chunk makes reads ~10x faster; results are
# unchanged.
H5_CHUNK_CACHE_BYTES = 64 * 1024**2


class NoDataInWindow(ValueError):
    """Raised when an HDF5 group has no records in the requested interval."""


@dataclass(frozen=True)
class VariableSpec:
    """Describe one HDF5 variable and its output representation."""

    source: str
    output: str
    scale: float = 1.0
    offset: float = 0.0
    output_unit: str | None = None


@dataclass
class InstrumentWindow:
    """Measurements, quality flags, and metadata for one instrument."""

    data: pd.DataFrame
    flags: pd.DataFrame | None
    metadata: pd.DataFrame
    site: str
    product: str
    position: str


SONIC_VARIABLES = (
    VariableSpec("veloXaxs", "u_m_s", output_unit="m s-1"),
    VariableSpec("veloYaxs", "v_m_s", output_unit="m s-1"),
    VariableSpec("veloZaxs", "w_m_s", output_unit="m s-1"),
    VariableSpec("tempSoni", "sonic_temperature_K", output_unit="K"),
)


IRGA_VARIABLES = (
    VariableSpec(
        "rtioMoleDryCo2", "co2_dry_umol_mol", scale=1e6,
        output_unit="µmol mol-1",
    ),
    VariableSpec(
        "rtioMoleDryH2o", "h2o_dry_mmol_mol", scale=1e3,
        output_unit="mmol mol-1",
    ),
    VariableSpec(
        "densMoleCo2", "co2_molar_density_mol_m3", output_unit="mol m-3"
    ),
    VariableSpec(
        "densMoleH2o", "h2o_molar_density_mol_m3", output_unit="mol m-3"
    ),
)


def _utc_timestamp(value: TimeLike) -> pd.Timestamp:
    """Return a timezone-aware UTC timestamp; naive input is treated as UTC."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _decode_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _decode_attribute(value: object) -> object:
    """Convert common HDF5 attribute values to ordinary Python objects."""

    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode_attribute(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def lower_bound_time(dataset: h5py.Dataset, target: TimeLike) -> int:
    """Find the first record at or after *target* without loading all times.

    The HDF5 timestamp dataset must be sorted in chronological order.
    """

    target_utc = _utc_timestamp(target)
    left, right = 0, len(dataset)

    while left < right:
        middle = (left + right) // 2
        timestamp = _utc_timestamp(_decode_text(dataset[middle]))
        if timestamp < target_utc:
            left = middle + 1
        else:
            right = middle

    return left


def _time_selection(
    dataset: h5py.Dataset,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[slice, pd.DatetimeIndex]:
    first = lower_bound_time(dataset, start)
    last = lower_bound_time(dataset, end)

    if first == last:
        raise NoDataInWindow(f"No records in [{start}, {end}).")

    selection = slice(first, last)
    text = [_decode_text(value) for value in dataset[selection]]
    time = pd.DatetimeIndex(pd.to_datetime(text, format="ISO8601", utc=True))

    if not time.is_monotonic_increasing:
        raise ValueError("Selected timestamps are not ordered.")
    if time.has_duplicates:
        raise ValueError("Selected timestamps contain duplicates.")

    return selection, time


def _site_name(file: h5py.File, site: str | None) -> str:
    if site is not None:
        if site not in file or "dp0p" not in file[site]:
            raise KeyError(f"Site {site!r} does not contain a dp0p group.")
        return site

    candidates = [
        name
        for name, obj in file.items()
        if isinstance(obj, h5py.Group) and "dp0p" in obj
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Could not infer one NEON site group; "
            f"found {candidates or 'none'}. Pass site= explicitly."
        )
    return candidates[0]


def _position_name(
    file: h5py.File,
    site: str,
    product: str,
    position: str | None,
) -> str:
    base_path = f"/{site}/dp0p/data/{product}"
    if base_path not in file:
        raise KeyError(f"Missing HDF5 group {base_path!r}.")

    base = file[base_path]
    available = [
        name
        for name, obj in base.items()
        if isinstance(obj, h5py.Group) and "time" in obj
    ]

    if position is not None:
        if position not in available:
            raise KeyError(
                f"Position {position!r} is unavailable for {product!r}; "
                f"choose from {available}."
            )
        return position

    if len(available) != 1:
        raise ValueError(
            f"Could not infer one position for {product!r}; found {available}. "
            "Pass position= explicitly."
        )
    return available[0]


def available_positions(
    filename: PathLike,
    product: str,
    *,
    site: str | None = None,
) -> list[str]:
    """List the instrument positions available for a dp0p product."""

    with h5py.File(filename, "r", rdcc_nbytes=H5_CHUNK_CACHE_BYTES) as file:
        resolved_site = _site_name(file, site)
        base_path = f"/{resolved_site}/dp0p/data/{product}"
        if base_path not in file:
            return []
        return sorted(
            name
            for name, obj in file[base_path].items()
            if isinstance(obj, h5py.Group) and "time" in obj
        )


def _read_columns(
    group: h5py.Group,
    selection: slice,
    time: pd.DatetimeIndex,
    variables: Sequence[VariableSpec],
    *,
    strict: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [spec.source for spec in variables if spec.source not in group]
    if strict and missing:
        raise KeyError(f"Missing required variables in {group.name}: {missing}")

    columns: dict[str, np.ndarray] = {}
    metadata_rows: list[dict[str, object]] = []

    for spec in variables:
        if spec.source not in group:
            continue

        dataset = group[spec.source]
        values = np.asarray(dataset[selection])
        if values.ndim != 1:
            raise ValueError(
                f"Expected a one-dimensional dataset at {dataset.name!r}, "
                f"found shape {values.shape}."
            )
        columns[spec.output] = values * spec.scale + spec.offset

        row: dict[str, object] = {
            "variable": spec.output,
            "source": spec.source,
            "hdf5_path": dataset.name,
            "scale": spec.scale,
            "offset": spec.offset,
            "output_unit": spec.output_unit,
        }
        row.update(
            {str(key): _decode_attribute(value) for key, value in dataset.attrs.items()}
        )
        metadata_rows.append(row)

    data = pd.DataFrame(columns, index=time)
    data.index.name = "time"
    if metadata_rows:
        metadata = pd.DataFrame(metadata_rows).set_index("variable")
    else:
        metadata = pd.DataFrame(
            columns=["source", "hdf5_path", "scale", "offset", "output_unit"]
        ).rename_axis("variable")
    return data, metadata


def _read_flags(
    file: h5py.File,
    path: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    measurement_time: pd.DatetimeIndex,
) -> pd.DataFrame:
    if path not in file:
        raise KeyError(f"Missing quality group {path!r}.")

    group = file[path]
    selection, flag_time = _time_selection(group["time"], start, end)
    if not measurement_time.equals(flag_time):
        raise ValueError(
            f"Measurement and quality timestamps do not align in {path!r}."
        )

    columns: dict[str, np.ndarray] = {}
    for name, obj in group.items():
        if name == "time" or not isinstance(obj, h5py.Dataset):
            continue
        values = np.asarray(obj[selection])
        if values.ndim == 1:
            columns[name] = values

    flags = pd.DataFrame(columns, index=flag_time)
    flags.index.name = "time"
    return flags


def read_instrument_window(
    filename: PathLike,
    start: TimeLike,
    end: TimeLike,
    *,
    product: str,
    variables: Sequence[VariableSpec],
    site: str | None = None,
    position: str | None = None,
    include_flags: bool = True,
    strict: bool = True,
) -> InstrumentWindow:
    """Read one NEON dp0p instrument for the half-open interval [start, end)."""

    start_utc = _utc_timestamp(start)
    end_utc = _utc_timestamp(end)
    if end_utc <= start_utc:
        raise ValueError("end must be later than start.")

    with h5py.File(filename, "r", rdcc_nbytes=H5_CHUNK_CACHE_BYTES) as file:
        resolved_site = _site_name(file, site)
        resolved_position = _position_name(
            file, resolved_site, product, position
        )
        data_path = (
            f"/{resolved_site}/dp0p/data/{product}/{resolved_position}"
        )
        group = file[data_path]
        selection, time = _time_selection(group["time"], start_utc, end_utc)
        data, metadata = _read_columns(
            group, selection, time, variables, strict=strict
        )

        flags = None
        if include_flags:
            quality_path = (
                f"/{resolved_site}/dp0p/qfqm/{product}/{resolved_position}"
            )
            flags = _read_flags(
                file, quality_path, start_utc, end_utc, time
            )

    return InstrumentWindow(
        data=data,
        flags=flags,
        metadata=metadata,
        site=resolved_site,
        product=product,
        position=resolved_position,
    )


def read_sonic_window(
    filename: PathLike,
    start: TimeLike,
    end: TimeLike,
    *,
    site: str | None = None,
    position: str | None = None,
    include_flags: bool = True,
) -> InstrumentWindow:
    """Read the three wind components and sonic temperature."""

    result = read_instrument_window(
        filename,
        start,
        end,
        product="soni",
        variables=SONIC_VARIABLES,
        site=site,
        position=position,
        include_flags=include_flags,
    )
    result.data["sonic_temperature_C"] = (
        result.data["sonic_temperature_K"] - 273.15
    )
    return result


def read_irga_window(
    filename: PathLike,
    start: TimeLike,
    end: TimeLike,
    *,
    site: str | None = None,
    position: str | None = None,
    include_flags: bool = True,
    include_densities: bool = True,
) -> InstrumentWindow:
    """Read dry CO2/H2O mole fractions and, optionally, molar densities."""

    variables = IRGA_VARIABLES if include_densities else IRGA_VARIABLES[:2]
    return read_instrument_window(
        filename,
        start,
        end,
        product="irgaTurb",
        variables=variables,
        site=site,
        position=position,
        include_flags=include_flags,
    )


def _empty_measurement_frame(columns: Sequence[str]) -> pd.DataFrame:
    index = pd.DatetimeIndex([], tz="UTC", name="time")
    return pd.DataFrame(index=index, columns=list(columns), dtype=float)


def _mask_instrument_flags(
    window: InstrumentWindow,
    *,
    mask_not_evaluated: bool,
    agc_is_fraction: bool = True,
) -> pd.DataFrame:
    """Mask instrument measurements when any quality check fails."""

    if window.flags is None:
        raise ValueError("Quality flags were not read for this instrument.")

    flags = window.flags
    flagged = flags.eq(1)

    if mask_not_evaluated:
        flagged |= flags.eq(-1)

    agc_name = "qfIrgaTurbAgc"

    if agc_name in flags.columns:
        agc = flags[agc_name]
        not_evaluated = agc.isna() | agc.eq(-1)

        if agc_is_fraction:
            # Fractional diagnostic: 0.50–1.00 passes.
            # Replace the generic rule, which incorrectly flags 1.00.
            agc_bad = (agc.lt(0.50) | agc.gt(1.00)) & ~not_evaluated
        else:
            # Derived quality flag: 0 passes, 1 fails.
            agc_bad = agc.eq(1)

        if mask_not_evaluated:
            agc_bad |= not_evaluated

        flagged[agc_name] = agc_bad

    data = window.data.copy()
    data.loc[flagged.any(axis="columns"), :] = np.nan
    return data


def _reindex_20_hz(
    data: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Place observations on the epoch-aligned, half-open 20 Hz UTC grid."""

    grid = pd.date_range(
        start=start.ceil("50ms"),
        end=end,
        freq="50ms",
        inclusive="left",
        name="time",
    )

    off_grid = data.index.difference(grid)
    if not off_grid.empty:
        examples = [str(value) for value in off_grid[:3]]
        raise ValueError(
            "Found timestamps that are not on the expected 20 Hz (50 ms) "
            f"UTC grid, for example {examples}. Refusing to round them silently."
        )

    return data.reindex(grid)


def read_neon_turbulence(
    filename: PathLike,
    start: TimeLike,
    end: TimeLike,
    *,
    site: str | None = None,
    position: str | None = None,
    include_densities: bool = True,
    mask_flagged: bool = False,
    mask_not_evaluated: bool = False,
) -> pd.DataFrame:
    """Read and combine NEON sonic and IRGA measurements on a 20 Hz grid.

    The returned index is a continuous, UTC, 50 ms grid over the half-open
    interval ``[start, end)``. Missing observations are represented by NaN.

    When ``mask_flagged`` is true, a sample with any flag equal to 1 is set to
    NaN for that instrument only: sonic flags mask sonic columns and IRGA flags
    mask IRGA columns. Set ``mask_not_evaluated`` to true to also mask flag
    value -1. This option has an effect only when ``mask_flagged`` is true.

    No interpolation or IRGA lag correction is performed.
    """

    start_utc = _utc_timestamp(start)
    end_utc = _utc_timestamp(end)
    if end_utc <= start_utc:
        raise ValueError("end must be later than start.")

    read_flags = mask_flagged

    try:
        sonic = read_sonic_window(
            filename,
            start_utc,
            end_utc,
            site=site,
            position=position,
            include_flags=read_flags,
        )
        sonic_data = (
            _mask_instrument_flags(
                sonic, mask_not_evaluated=mask_not_evaluated
            )
            if mask_flagged
            else sonic.data
        )
    except NoDataInWindow:
        sonic_data = _empty_measurement_frame(
            [spec.output for spec in SONIC_VARIABLES]
            + ["sonic_temperature_C"]
        )

    irga_variables = IRGA_VARIABLES if include_densities else IRGA_VARIABLES[:2]
    try:
        irga = read_irga_window(
            filename,
            start_utc,
            end_utc,
            site=site,
            position=position,
            include_flags=read_flags,
            include_densities=include_densities,
        )
        irga_data = (
            _mask_instrument_flags(
                irga, mask_not_evaluated=mask_not_evaluated
            )
            if mask_flagged
            else irga.data
        )
    except NoDataInWindow:
        irga_data = _empty_measurement_frame(
            [spec.output for spec in irga_variables]
        )

    sonic_data = _reindex_20_hz(sonic_data, start_utc, end_utc)
    irga_data = _reindex_20_hz(irga_data, start_utc, end_utc)

    return pd.concat([sonic_data, irga_data], axis="columns")


def iter_instrument_windows(
    filenames: Iterable[PathLike],
    start: TimeLike,
    end: TimeLike,
    *,
    product: str,
    variables: Sequence[VariableSpec],
    site: str | None = None,
    position: str | None = None,
    include_flags: bool = True,
    strict: bool = True,
) -> Iterator[tuple[Path, InstrumentWindow]]:
    """Yield non-empty windows one file at a time for bounded memory use."""

    for filename in map(Path, filenames):
        try:
            result = read_instrument_window(
                filename,
                start,
                end,
                product=product,
                variables=variables,
                site=site,
                position=position,
                include_flags=include_flags,
                strict=strict,
            )
        except NoDataInWindow:
            continue
        yield filename, result


def concatenate_windows(
    windows: Iterable[InstrumentWindow],
) -> InstrumentWindow:
    """Concatenate windows after verifying instrument identity and timestamps."""

    items = list(windows)
    if not items:
        raise NoDataInWindow("No input window contains records.")

    identity = {(item.site, item.product, item.position) for item in items}
    if len(identity) != 1:
        raise ValueError(f"Cannot combine different instrument groups: {identity}")

    data_columns = {tuple(item.data.columns) for item in items}
    if len(data_columns) != 1:
        raise ValueError(f"Input files have different data columns: {data_columns}")

    data = pd.concat([item.data for item in items]).sort_index()
    if data.index.has_duplicates:
        raise ValueError("Files contain overlapping or duplicate measurement times.")

    if all(item.flags is not None for item in items):
        flag_columns = {tuple(item.flags.columns) for item in items if item.flags is not None}
        if len(flag_columns) != 1:
            raise ValueError(
                f"Input files have different quality-flag columns: {flag_columns}"
            )
        flags = pd.concat([item.flags for item in items]).sort_index()  # type: ignore[arg-type]
        if flags.index.has_duplicates:
            raise ValueError("Files contain overlapping or duplicate quality times.")
    elif all(item.flags is None for item in items):
        flags = None
    else:
        raise ValueError("Some input windows have flags and others do not.")

    first = items[0]
    return InstrumentWindow(
        data=data,
        flags=flags,
        metadata=first.metadata.copy(),
        site=first.site,
        product=first.product,
        position=first.position,
    )


def read_many_sonic(
    filenames: Iterable[PathLike],
    start: TimeLike,
    end: TimeLike,
    **kwargs: object,
) -> InstrumentWindow:
    """Read and concatenate sonic data from multiple daily files."""

    pairs = iter_instrument_windows(
        filenames,
        start,
        end,
        product="soni",
        variables=SONIC_VARIABLES,
        **kwargs,
    )
    result = concatenate_windows(window for _, window in pairs)
    result.data["sonic_temperature_C"] = (
        result.data["sonic_temperature_K"] - 273.15
    )
    return result


def read_many_irga(
    filenames: Iterable[PathLike],
    start: TimeLike,
    end: TimeLike,
    *,
    include_densities: bool = True,
    **kwargs: object,
) -> InstrumentWindow:
    """Read and concatenate IRGA data from multiple daily files."""

    variables = IRGA_VARIABLES if include_densities else IRGA_VARIABLES[:2]
    pairs = iter_instrument_windows(
        filenames,
        start,
        end,
        product="irgaTurb",
        variables=variables,
        **kwargs,
    )
    return concatenate_windows(window for _, window in pairs)


def combine_sonic_irga(
    sonic: InstrumentWindow,
    irga: InstrumentWindow,
) -> pd.DataFrame:
    """Combine data only when sonic and IRGA timestamps match exactly.

    This function deliberately does not interpolate or apply an IRGA lag
    correction; those are scientific processing decisions, not file I/O.
    """

    if not sonic.data.index.equals(irga.data.index):
        raise ValueError(
            "Sonic and IRGA timestamps do not match exactly. Keep them separate "
            "or perform an explicit synchronization/lag-correction step."
        )
    return pd.concat([sonic.data, irga.data], axis="columns")


__all__ = [
    "IRGA_VARIABLES",
    "SONIC_VARIABLES",
    "InstrumentWindow",
    "NoDataInWindow",
    "VariableSpec",
    "available_positions",
    "combine_sonic_irga",
    "concatenate_windows",
    "iter_instrument_windows",
    "lower_bound_time",
    "read_instrument_window",
    "read_irga_window",
    "read_many_irga",
    "read_many_sonic",
    "read_neon_turbulence",
    "read_sonic_window",
]
