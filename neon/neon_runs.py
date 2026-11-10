#!/usr/bin/env python3
"""Export 20 Hz NEON turbulence data for selected 30-minute runs of one site/year.

Pipeline
    1. Obtain or reuse the annual footprint CSV ({SITE}_{YEAR}-stat.csv, neon_flux.py).
    2. Select qualifying 30-min runs (rules in the "Run selection" section;
       site timezone and default thresholds in the configuration section).
    3. Work out the daily ECTE files and months those runs need.
    4. Download months with missing files via neon_month.sh (one call per
       month, several months concurrently).
    5. Read each daily file once per block of runs with
       neon2pd.read_neon_turbulence and cut the block into runs.
    6. Write one file per run plus a manifest describing every selected run.
    Optional (--high-pass): per local day, also read a continuous buffered
    section around the selected runs, gap-fill a working copy, high-pass
    filter it once, and write the runs cut from it to --high-pass-outdir.

Command line
    python neon_runs.py 2024 --dry-run
    python neon_runs.py 2024 --months 2 --max-runs 5 --no-download --outdir /tmp/runs
    python neon_runs.py 2024 --download-only --download-workers 4
    python neon_runs.py 2024 --workers 4 --max-memory-gb 8
    python neon_runs.py 2024 --high-pass --high-pass-buffer-minutes 60

Time convention
    The time-of-day window is read in the site's local time (SITE_TIMEZONES or
    --timezone). Everything else, including file names, is UTC. The footprint
    `timeBgn` T labels the start of its averaging interval (NEON's timeEnd is
    T + 29:59.950), so a run covers the half-open interval [T, T + 30 min):
    36000 samples at T, T + 0.05 s, ..., T + 29:59.95. Adjacent runs never share a sample. Daily files hold one UTC
    day [D 00:00Z, D+1 00:00Z), so a 30-min-aligned run never spans two files.

Outputs (under --outdir)
    {SITE}/{YEAR}/{MM}/{SITE}_{YYYYMMDDTHHMMSS}Z_20hz.csv   one file per run
    {SITE}/{YEAR}/{SITE}_{YEAR}_manifest.csv                 one row per selected run
    {SITE}/{YEAR}/settings_{hash}.json                       settings, units, versions
    with --high-pass also {SITE}/{YEAR}/{SITE}_{YEAR}_highpass_columns.csv (per-column
    gap diagnostics and raw run means), highpass_settings_{hash}.json, and the filtered
    runs under --high-pass-outdir with the same relative paths (Parquet files also hold
    the raw run means in DataFrame.attrs["raw_mean"]). --high-pass-flat puts the filtered
    runs directly in --high-pass-outdir; --no-keep-unfiltered writes no unfiltered runs
    (--outdir then holds only manifests and settings). neon_years.py runs several years
    this way.

Exit status: 0 when every run in scope was exported or deliberately skipped,
2 when some runs failed or their daily file is missing (see the manifest),
1 on a fatal error.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import errno
import fcntl
import gc
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import os
import pickle
import re
import resource
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd

from neon2pd import (
    H5_CHUNK_CACHE_BYTES,
    IRGA_VARIABLES,
    SONIC_VARIABLES,
    available_positions,
    lower_bound_time,
    read_neon_turbulence,
)

log = logging.getLogger("neon_runs")

HERE = Path(__file__).resolve().parent
MONTH_SCRIPT = HERE / "neon_month.sh"

DEFAULT_SITE = "CPER"
DEFAULT_RAW_DIR = Path("/mnt/shared/home/andria/projects/irreversibility/data/neon/turb20hz") 
DEFAULT_OUTDIR = Path("/mnt/shared/home/andria/projects/irreversibility/data/neon/runs20hz")
DEFAULT_FLUX_DIR = HERE / "data" / "flux"          # holds {SITE}_{YEAR}-stat.csv
DEFAULT_FLUX_SAVEPATH = Path("/mnt/shared/home/andria/projects/irreversibility/data/neon/flux_temp")  # neon_flux.DEFAULT_SAVEPATH

RUN_LENGTH = pd.Timedelta(minutes=30)
SAMPLE_PERIOD = pd.Timedelta(milliseconds=50)
SAMPLING_HZ = 20
EXPECTED_SAMPLES = RUN_LENGTH // SAMPLE_PERIOD  # 36000

CSV_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
ISO_UTC = "%Y-%m-%dT%H:%M:%SZ"

# Rough sizes used only for dry-run estimates (CPER, Feb 2024).
RAW_DAY_BYTES = 117e6
CSV_RUN_BYTES = 7.0e6

# Peak worker memory measured with read_neon_turbulence on one CPER daily file:
# ~0.25 GB for a 30-min read, ~0.85 GB for 6 h, ~3 GB for 24 h.
WORKER_BASE_MB = 250
WORKER_MB_PER_HOUR = 120
# Extra per hour of a high-pass section held in memory (data, working copy,
# FFT); an estimate, see the worker peak in the log.
HP_WORKER_MB_PER_SECTION_HOUR = 40
PARENT_MB = 500
MAX_TASKS_PER_CHILD = 20

WRITTEN = ("exported", "incomplete_exported")


# ---------------------------------------------------------------------------
# Site configuration and selection defaults (edit here; CLI flags override)
# ---------------------------------------------------------------------------

# Local timezone of each site, used to read the time-of-day window; NEON data
# are in UTC. "Etc/GMT+7" is UTC-7 (MST) all year (POSIX sign convention), so
# the window stays fixed relative to the sun; "America/Denver" would follow
# daylight saving time instead. Sites not listed here need --timezone.
SITE_TIMEZONES: dict[str, str] = {
    "CPER": "Etc/GMT+7",
}
LOCAL_HOUR_START = "10:00"    # time_of_day: local run start >= LOCAL_HOUR_START
LOCAL_HOUR_END = "16:00"      # time_of_day: local run start <  LOCAL_HOUR_END ("24:00" = midnight)
NEAR_NEUTRAL_ZETA_MAX = 0.1   # near_neutral: |paraStbl| < NEAR_NEUTRAL_ZETA_MAX


# ---------------------------------------------------------------------------
# Optional high-pass filtering (edit here; CLI flags override)
#
# Filtering never changes which runs are selected or how unfiltered runs are
# written. When enabled, the selected runs of each local day are covered by
# one continuous section, [first run start - buffer, last run end + buffer),
# read from the daily files (including the time between runs and adjacent UTC
# days). A separate working copy is gap-filled within the limits below, each
# signal column is filtered once over the whole section, and the runs are cut
# from the filtered section at their original timestamps. Filtered runs go to
# HIGH_PASS_OUTPUT_DIR with the same relative path and file name as the
# unfiltered ones. The buffer reduces edge effects of the filter on the runs
# but does not guarantee they are negligible (NEON_RUNS.md, section 10).
# ---------------------------------------------------------------------------

def high_pass_filter(
    signal: np.ndarray,
    dt: float,
    cutoff_freq: float,
) -> np.ndarray:
    """
    FFT-based ideal high-pass filter.

    Parameters
    ----------
    signal : ndarray, shape (N,)
        Finite, uniformly sampled input time series.
    dt : float
        Sampling interval [s].
    cutoff_freq : float
        Cutoff frequency [Hz]. Frequencies strictly below
        this value are zeroed.

    Returns
    -------
    ndarray
        Filtered signal, with the same length as the input.
    """
    N = len(signal)
    freq = np.fft.fftfreq(N, d=dt)
    fft_vals = np.fft.fft(signal)
    fft_vals[np.abs(freq) < cutoff_freq] = 0.0
    return np.fft.ifft(fft_vals).real


ENABLE_HIGH_PASS_FILTER = False
HIGH_PASS_CUTOFF_HZ = 1.0 / (5 * 60)     # frequencies strictly below this are removed
HIGH_PASS_BUFFER_MINUTES = 60            # context on each side of a local day's selected runs
HIGH_PASS_OUTPUT_DIR = Path("/mnt/shared/home/andria/projects/irreversibility/data/neon/runs20hz_highpass")  # must differ from --outdir
HIGH_PASS_COLUMNS: list[str] | None = None  # None = every HIGH_PASS_ELIGIBLE_COLUMNS in the run files
# Any callable with this signature, called as f(signal=..., dt=..., cutoff_freq=...).
# Worker processes receive it by reference, so it must be a module-level function.
HIGH_PASS_FILTER_FUNCTION: Callable[..., np.ndarray] = high_pass_filter
# True: all filtered runs directly in HIGH_PASS_OUTPUT_DIR (no SITE/YEAR/MM
# folders; file names hold site and time, so years never collide).
HIGH_PASS_FLAT = False
# False: unfiltered runs are still read and classified (manifest status) but
# not written; only the filtered runs are kept. Needs filtering enabled and
# an --outdir without unfiltered runs (it then holds only manifests).
KEEP_UNFILTERED = True

# Gap filling applies only to the working copy that is filtered; unfiltered
# runs keep their NaNs, and filled samples never count as valid. The limits
# are conservative starting points chosen from CPER Feb 2024 (99% of gaps
# <= 5 s; median run misses ~0.2% per instrument), not general thresholds.
GAP_FILL_METHOD = "interpolate"          # or "mean": the column's valid mean over the section
GAP_FILL_INTERPOLATION_METHOD = "time"   # pandas Series.interpolate method for "interpolate"
GAP_FILL_MAX_GAP_SECONDS = 5.0           # longest gap filled; also the most trimmed from each edge
GAP_FILL_MAX_MISSING_FRACTION = 0.01     # per column, in each run and in its whole section

HIGH_PASS_DT_S = 1 / SAMPLING_HZ         # 0.05 s; checked against the timestamps

# Continuous physical measurements in the run files that may be filtered: wind
# components, sonic temperature (K and degC), CO2/H2O mixing ratios and molar
# densities. Listed from the neon2pd schema instead of "all numeric columns",
# so flags, counters, or angles (e.g. wind direction) added to the outputs
# later are never filtered by default.
HIGH_PASS_ELIGIBLE_COLUMNS: tuple[str, ...] = (
    *(s.output for s in SONIC_VARIABLES), "sonic_temperature_C",
    *(s.output for s in IRGA_VARIABLES))


# ---------------------------------------------------------------------------
# Run selection
#
# A criterion takes the footprint table (one row per 30-min interval,
# `timeBgn` tz-aware UTC) and the SelectionConfig and returns a boolean
# Series. A run is selected when every enabled criterion is True; NaN never
# passes. To add a rule: write a function, register it in CRITERIA, add its
# thresholds to SelectionConfig and parse_args, and list any footprint columns
# it uses in SELECTION_COLUMNS so they appear in the manifest.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SelectionConfig:
    timezone: str                # local timezone of the site (IANA name)
    criteria: tuple[str, ...] = ("time_of_day", "near_neutral")
    zeta_max: float = NEAR_NEUTRAL_ZETA_MAX
    hour_start: str = LOCAL_HOUR_START
    hour_end: str = LOCAL_HOUR_END

    def describe(self) -> str:
        parts = []
        if "time_of_day" in self.criteria:
            parts.append(f"local start in [{self.hour_start}, {self.hour_end}) {self.timezone}")
        if "near_neutral" in self.criteria:
            parts.append(f"|paraStbl| < {self.zeta_max}")
        parts += [c for c in self.criteria if c not in ("time_of_day", "near_neutral")]
        return " AND ".join(parts)


def _parse_hhmm(text: str) -> dtime | None:
    """Parse HH:MM; '24:00' returns None (no upper bound)."""
    if text == "24:00":
        return None
    return datetime.strptime(text, "%H:%M").time()


def near_neutral(stats: pd.DataFrame, cfg: SelectionConfig) -> pd.Series:
    """Near-neutral stability: |(z - d)/L| < zeta_max (NEON paraStbl)."""
    return stats["paraStbl"].abs() < cfg.zeta_max


def resolve_timezone(site: str, override: str | None) -> str:
    """Local timezone for `site`: --timezone, else SITE_TIMEZONES; required."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    name = override or SITE_TIMEZONES.get(site)
    if name is None:
        raise SystemExit(
            f"No local timezone configured for site {site}. Pass --timezone (e.g. Etc/GMT+7 "
            "for UTC-7 standard time) or add the site to SITE_TIMEZONES in neon_runs.py.")
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise SystemExit(f"Unknown timezone {name!r}: {exc}") from exc
    return name


def time_of_day(stats: pd.DataFrame, cfg: SelectionConfig) -> pd.Series:
    """Local run start time within [hour_start, hour_end) in the site timezone."""
    clock = stats["timeBgn"].dt.tz_convert(cfg.timezone).dt.time
    start, end = _parse_hhmm(cfg.hour_start), _parse_hhmm(cfg.hour_end)
    passed = clock >= start
    if end is not None:
        passed &= clock < end
    return passed


CRITERIA: dict[str, Callable[[pd.DataFrame, SelectionConfig], pd.Series]] = {
    "time_of_day": time_of_day,
    "near_neutral": near_neutral,
}

# Footprint columns copied into the manifest for each selected run.
SELECTION_COLUMNS = ("paraStbl", "distObkv", "veloFric")


def selection_config(args: argparse.Namespace) -> SelectionConfig:
    """The selection rule given by the command line (also used by neon_years.py)."""
    return SelectionConfig(
        timezone=resolve_timezone(args.site, args.timezone), criteria=tuple(args.criteria),
        zeta_max=args.zeta_max, hour_start=args.hour_start, hour_end=args.hour_end)


def select_runs(stats: pd.DataFrame, cfg: SelectionConfig) -> pd.DataFrame:
    """Return the footprint rows that pass every enabled criterion."""
    unknown = [name for name in cfg.criteria if name not in CRITERIA]
    if unknown:
        raise ValueError(f"Unknown criteria {unknown}; choose from {sorted(CRITERIA)}")

    mask = pd.Series(True, index=stats.index)
    for name in cfg.criteria:
        passed = CRITERIA[name](stats, cfg).fillna(False).astype(bool)
        log.info("Criterion %-12s passes %5d of %d intervals", name, passed.sum(), len(stats))
        mask &= passed
    log.info("Selected %d runs: %s", mask.sum(), cfg.describe())
    return stats.loc[mask]


# ---------------------------------------------------------------------------
# Footprint CSV
# ---------------------------------------------------------------------------

def load_footprint(
    year: int,
    site: str,
    flux_dir: Path,
    flux_savepath: Path,
    *,
    download: bool,
    cleanup: bool,
    csv_path: Path | None = None,
) -> pd.DataFrame:
    """Read (or create with neon_flux.process_year) the annual footprint CSV."""
    from neon_flux import process_year, stat_csv_path  # imports neonutilities; parent only

    path = csv_path or stat_csv_path(flux_dir, year, site)
    if not path.is_file():
        legacy = flux_dir / f"{year}-stat.csv"  # name used before the site was added
        if csv_path is None and legacy.is_file():
            raise FileNotFoundError(
                f"{path} not found, but {legacy} (old name, no site) exists. If it is for "
                f"{site}, copy it to {path.name} or pass --flux-csv {legacy}.")
        if csv_path is not None or not download:
            raise FileNotFoundError(
                f"Footprint CSV {path} not found. Create it with "
                f"`python neon_flux.py {year} --site {site} --outdir {flux_dir}` "
                "or run without --no-flux-download."
            )
        log.info("Footprint CSV %s missing; running neon_flux.process_year", path)
        path = process_year(year, site=site, savepath=flux_savepath, outdir=flux_dir,
                            cleanup=cleanup)
    log.info("Footprint CSV: %s", path)

    stats = pd.read_csv(path)
    missing = sorted({"timeBgn", *SELECTION_COLUMNS} - set(stats.columns))
    if missing:
        raise ValueError(f"{path} lacks columns {missing}; regenerate it with neon_flux.py")

    # process_year stores timeBgn as naive UTC (tz stripped after stack_eddy).
    t = pd.to_datetime(stats["timeBgn"])
    stats["timeBgn"] = t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
    stats = stats.sort_values("timeBgn").reset_index(drop=True)

    if stats["timeBgn"].duplicated().any():
        raise ValueError(f"{path} contains duplicate timeBgn values")
    if not (stats["timeBgn"].dt.year == year).all():
        raise ValueError(f"{path} contains timestamps outside {year}; is it the right file?")
    if not (stats["timeBgn"] == stats["timeBgn"].dt.floor(RUN_LENGTH)).all():
        raise ValueError(f"{path}: timeBgn values are not aligned to {RUN_LENGTH}")

    full_year = pd.Timestamp(f"{year + 1}-01-01") - pd.Timestamp(f"{year}-01-01")
    log.info("Footprint intervals: %d of %d in %d (%s to %s)", len(stats),
             full_year // RUN_LENGTH, year, stats["timeBgn"].min(), stats["timeBgn"].max())
    return stats


# ---------------------------------------------------------------------------
# Naming and planning
# ---------------------------------------------------------------------------

def daily_filename(site: str, domain: str, day: str) -> str:
    """Daily ECTE file name written by neon_month.sh (day as YYYY-MM-DD)."""
    return f"NEON.{domain}.{site}.IP0.00200.001.ecte.{day}.l0p.h5"


def make_run_id(site: str, start: pd.Timestamp) -> str:
    return f"{site}_{start.strftime('%Y%m%dT%H%M%S')}Z"


def run_output_path(outdir: Path, site: str, start: pd.Timestamp, fmt: str,
                    flat: bool = False) -> Path:
    name = f"{make_run_id(site, start)}_20hz.{fmt}"
    return outdir / name if flat else outdir / site / start.strftime("%Y") / start.strftime("%m") / name


def infer_domain(site: str, raw_dir: Path, flux_savepath: Path, allow_network: bool) -> str:
    """Find the NEON domain (e.g. D10) from local file names, else the NEON API."""
    pattern = re.compile(rf"NEON\.(D\d\d)\.{re.escape(site)}\.")
    for directory in (raw_dir, flux_savepath / "filesToStack00200"):
        if directory.is_dir():
            for path in directory.iterdir():
                if match := pattern.match(path.name):
                    return match.group(1)
    if allow_network:
        import urllib.request

        url = f"https://data.neonscience.org/api/v0/sites/{site}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.load(response)["data"]["domainCode"]
        except Exception as exc:  # noqa: BLE001 - any failure means "unknown"
            log.debug("Domain lookup at %s failed: %s", url, exc)
    raise SystemExit(f"Cannot determine the NEON domain of {site}; pass --domain (e.g. D10 for CPER)")


def iso(ts: pd.Timestamp) -> str:
    return ts.strftime(ISO_UTC)


def build_plan(selected: pd.DataFrame, site: str, domain: str, raw_dir: Path,
               outdir: Path, fmt: str, timezone_name: str) -> dict[str, dict]:
    """One manifest record per selected run, keyed by run_id, in time order.

    Months, days, and file names follow UTC (the files' convention);
    start_local only documents the run start in the site's local time.
    """
    records: dict[str, dict] = {}
    for row in selected.itertuples(index=False):
        start = row.timeBgn
        end = start + RUN_LENGTH
        day = start.floor("D")
        if (end - SAMPLE_PERIOD).floor("D") != day:
            raise ValueError(f"Run {start} crosses UTC midnight; daily files cannot cover it")
        rid = make_run_id(site, start)
        records[rid] = {
            "run_id": rid,
            "site": site,
            "month": start.strftime("%Y-%m"),
            "day": day.strftime("%Y-%m-%d"),
            "start_utc": iso(start),
            "end_utc_exclusive": iso(end),
            "start_local": start.tz_convert(timezone_name).isoformat(),
            **{col: getattr(row, col) for col in SELECTION_COLUMNS},
            "status": "pending",
            "reason": "not processed yet",
            "action": "",
            "raw_file": str(raw_dir / daily_filename(site, domain, day.strftime("%Y-%m-%d"))),
            "output_path": str(run_output_path(outdir, site, start, fmt)),
        }
    return records


# ---------------------------------------------------------------------------
# Extraction (runs inside worker processes; inputs and results are small)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExtractSettings:
    site: str
    position: str | None
    include_densities: bool
    mask_flagged: bool
    mask_not_evaluated: bool
    min_valid_fraction: float
    incomplete: str           # "export" or "skip"
    fmt: str                  # "csv" or "parquet"
    max_block_minutes: int    # performance only; not part of the fingerprint

    def columns(self) -> list[str]:
        """Column order produced by read_neon_turbulence."""
        irga = IRGA_VARIABLES if self.include_densities else IRGA_VARIABLES[:2]
        return ([s.output for s in SONIC_VARIABLES] + ["sonic_temperature_C"]
                + [s.output for s in irga])

    def fingerprint(self) -> str:
        """Hash of everything that changes an output file or a run's status."""
        content = asdict(self)
        content.pop("max_block_minutes")
        content.update(columns=self.columns(), run_seconds=RUN_LENGTH.total_seconds(),
                       sample_seconds=SAMPLE_PERIOD.total_seconds(),
                       csv_date_format=CSV_DATE_FORMAT)
        return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class RunTask:
    run_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    output: str


@dataclass(frozen=True)
class DayTask:
    day: str
    raw_file: str
    runs: tuple[RunTask, ...]
    settings: ExtractSettings

    def failed(self, reason: str) -> list[dict]:
        return failed_rows(self.runs, reason)


def _maxrss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def _attr_text(value: object) -> str:
    value = np.atleast_1d(value)[0]
    return value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)


def count_records(task: DayTask) -> dict[str, tuple[int, int]]:
    """Raw (sonic, IRGA) record counts per run, before grid alignment or masking.

    Also checks the files' declared sampling frequency. Uses the same
    position inference as neon2pd (exactly one position unless --position).
    """
    return count_intervals(task.raw_file, task.settings,
                           {run.run_id: (run.start, run.end) for run in task.runs})


def count_intervals(raw_file: str, s: ExtractSettings,
                    intervals: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
                    ) -> dict[str, tuple[int, int]]:
    """Raw (sonic, IRGA) record counts in each half-open [start, end) of one daily file."""
    counts = {key: [0, 0] for key in intervals}
    for k, product in enumerate(("soni", "irgaTurb")):
        if s.position is not None:
            position = s.position
        else:
            positions = available_positions(raw_file, product, site=s.site)
            if len(positions) != 1:
                raise ValueError(f"{product}: expected one position, found {positions}; pass --position")
            position = positions[0]
        with h5py.File(raw_file, "r", rdcc_nbytes=H5_CHUNK_CACHE_BYTES) as f:
            group = f[f"/{s.site}/dp0p/data/{product}"]
            freq = group.attrs.get("FreqSamp")
            if freq is not None and float(_attr_text(freq)) != SAMPLING_HZ:
                raise ValueError(f"{product} FreqSamp is {_attr_text(freq)} Hz, expected {SAMPLING_HZ}")
            times = group[f"{position}/time"]
            for key, (start, end) in intervals.items():
                counts[key][k] = lower_bound_time(times, end) - lower_bound_time(times, start)
    return {key: (a, b) for key, (a, b) in counts.items()}


def group_blocks(runs: tuple[RunTask, ...], max_minutes: int) -> list[list[RunTask]]:
    """Group time-ordered runs into blocks spanning at most max_minutes."""
    span = pd.Timedelta(minutes=max(max_minutes, RUN_LENGTH // pd.Timedelta(minutes=1)))
    blocks: list[list[RunTask]] = []
    for run in sorted(runs, key=lambda r: r.start):
        if blocks and run.end - blocks[-1][0].start <= span:
            blocks[-1].append(run)
        else:
            blocks.append([run])
    return blocks


def longest_true_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


def write_atomic(df: pd.DataFrame, path: Path, fmt: str) -> int:
    """Write to a temporary file in the same directory, then rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        if fmt == "csv":
            df.to_csv(tmp, date_format=CSV_DATE_FORMAT)
        else:
            df.to_parquet(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path.stat().st_size


def export_run(data: pd.DataFrame, run: RunTask, records: tuple[int, int],
               s: ExtractSettings, write: bool = True) -> dict:
    """Cut [start, end) from a block, check it, classify it, and maybe write it.

    write=False only classifies (used when the unfiltered file is reused but
    its filtered counterpart is made)."""
    sub = data.loc[(data.index >= run.start) & (data.index < run.end)]
    grid = pd.date_range(run.start, periods=EXPECTED_SAMPLES, freq=SAMPLE_PERIOD)
    if not sub.index.equals(grid):
        raise ValueError(f"time index is not the 20 Hz grid of the run ({len(sub)} samples)")

    columns = s.columns()
    sonic_cols = columns[:len(SONIC_VARIABLES) + 1]
    irga_cols = columns[len(SONIC_VARIABLES) + 1:]
    valid = sub.notna()
    valid_all = valid.all(axis=1).to_numpy()
    n_valid = int(valid_all.sum())
    fraction = n_valid / EXPECTED_SAMPLES
    detail = (f"{n_valid}/{EXPECTED_SAMPLES} samples valid in all variables; raw records "
              f"sonic {records[0]}, IRGA {records[1]}")

    if fraction >= s.min_valid_fraction:
        status, reason = "exported", f"complete enough (>= {s.min_valid_fraction}): {detail}"
    elif s.incomplete == "export":
        status, reason = "incomplete_exported", (f"below --min-valid-fraction {s.min_valid_fraction}, "
                                                 f"exported with NaN gaps (not filled): {detail}")
    else:
        status, reason = "skipped_incomplete", f"below --min-valid-fraction {s.min_valid_fraction}: {detail}"

    nbytes = write_atomic(sub, Path(run.output), s.fmt) if status in WRITTEN and write else None
    return {
        "run_id": run.run_id,
        "status": status,
        "reason": reason,
        "action": "written" if nbytes is not None else "none",
        "output_bytes": nbytes,
        "n_samples": len(sub),
        "sonic_records": records[0],
        "irga_records": records[1],
        "n_valid": n_valid,
        "n_valid_sonic": int(valid[sonic_cols].all(axis=1).sum()),
        "n_valid_irga": int(valid[irga_cols].all(axis=1).sum()),
        "valid_fraction": round(fraction, 6),
        "max_gap_s": longest_true_run(~valid_all) * SAMPLE_PERIOD.total_seconds(),
    }


def extract_day(task: DayTask) -> list[dict]:
    """Extract all requested runs from one daily file. Never raises."""
    t0 = time.perf_counter()
    s = task.settings
    name = Path(task.raw_file).name
    results: list[dict] = []

    def failed(runs, exc: BaseException, hint: str = "") -> list[dict]:
        return failed_rows(runs, f"{type(exc).__name__}: {exc}{hint}")

    try:
        counts = count_records(task)
    except Exception as exc:  # noqa: BLE001 - report per run, keep going
        results = failed(task.runs, exc, f" (reading {name}; if the file is truncated or "
                                         "corrupt, delete it and re-run to download it again)")
    else:
        for block in group_blocks(task.runs, s.max_block_minutes):
            try:
                data = read_neon_turbulence(
                    task.raw_file, block[0].start, block[-1].end,
                    site=s.site, position=s.position,
                    include_densities=s.include_densities,
                    mask_flagged=s.mask_flagged,
                    mask_not_evaluated=s.mask_not_evaluated,
                )
                if list(data.columns) != s.columns():
                    raise KeyError(f"expected columns {s.columns()}, got {list(data.columns)}")
            except Exception as exc:  # noqa: BLE001
                results += failed(block, exc, f" (reading {name})")
                continue
            for run in block:
                try:
                    results.append(export_run(data, run, counts[run.run_id], s))
                except Exception as exc:  # noqa: BLE001
                    results += failed([run], exc)
            del data
        gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    for row in results:
        row.update(task_seconds=elapsed, worker_maxrss_mb=round(_maxrss_mb()),
                   processed_at_utc=datetime.now(timezone.utc).strftime(ISO_UTC))
    return results


# ---------------------------------------------------------------------------
# High-pass filtering of continuous sections (runs inside worker processes;
# procedure and settings in the configuration section at the top)
# ---------------------------------------------------------------------------

# hp_status values: filtered, skipped_gaps (gap limits), skipped_unfiltered
# (unfiltered run not written), skipped_context (daily file for the section
# missing), failed, conflict, pending. The first three repeat when re-run
# with the same settings and data, so they are reused on resume.
HP_DONE = ("filtered", "skipped_gaps", "skipped_unfiltered")
HP_BAD = ("failed", "conflict", "pending", "skipped_context")

# Filtered Parquet files carry the raw run means in DataFrame.attrs, which
# pandas stores as JSON in the Parquet schema metadata (key PANDAS_ATTRS) and
# restores in read_parquet. Metadata only: the column data are unchanged.
# CSV cannot hold it; the means are also in the companion columns file.
RAW_MEAN_ATTR = "raw_mean"
RAW_MEAN_DEFINITION = ("mean of the valid (non-NaN) samples of each column of the unfiltered run "
                       "[start, end), before gap filling and high-pass filtering; null if none valid")


def raw_means(values: np.ndarray) -> np.ndarray:
    """Per-column mean of the finite samples (np.nanmean, NaN without a warning if none)."""
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    total = np.where(valid, values, 0.0).sum(axis=0)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


@dataclass(frozen=True)
class HighPassSettings:
    outdir: str
    cutoff_hz: float
    buffer_minutes: int
    columns: tuple[str, ...]
    function: Callable[..., np.ndarray]
    function_name: str
    function_digest: str        # sha1 of the function source ("" if unavailable)
    dt_s: float
    gap_fill_method: str        # "interpolate" or "mean"
    interpolation_method: str
    max_gap_s: float
    max_missing_fraction: float

    def content(self) -> dict:
        """Everything that determines the filtered values (not where they go)."""
        return {k: v for k, v in asdict(self).items() if k not in ("outdir", "function")}

    def fingerprint(self, base_fingerprint: str) -> str:
        content = self.content() | {"base_settings_hash": base_fingerprint}
        return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]

    def describe(self) -> str:
        fill = (f"interpolate ({self.interpolation_method})" if self.gap_fill_method == "interpolate"
                else self.gap_fill_method)
        return (f"{self.function_name}, cutoff {self.cutoff_hz:.6g} Hz, dt {self.dt_s} s, "
                f"buffer {self.buffer_minutes} min, columns {', '.join(self.columns)}; gaps: {fill}, "
                f"<= {self.max_gap_s} s each, <= {self.max_missing_fraction:.2%} missing per column")

    def manifest_fields(self) -> dict:
        return {
            "hp_function": self.function_name, "hp_cutoff_hz": self.cutoff_hz,
            "hp_dt_s": self.dt_s, "hp_columns": ";".join(self.columns),
            "hp_buffer_minutes": self.buffer_minutes, "gap_fill_method": self.gap_fill_method,
            "gap_fill_interpolation_method": (self.interpolation_method
                                              if self.gap_fill_method == "interpolate" else ""),
            "gap_fill_max_gap_s": self.max_gap_s,
            "gap_fill_max_missing_fraction": self.max_missing_fraction,
        }


@dataclass(frozen=True)
class SectionFile:
    day: str              # UTC date, YYYY-MM-DD
    raw_file: str
    available: bool       # on disk when the task was built


@dataclass(frozen=True)
class SectionTask:
    day: str                              # local date of the runs
    start: pd.Timestamp                   # requested section [start, end), UTC
    end: pd.Timestamp
    files: tuple[SectionFile, ...]        # UTC daily files covering the section
    runs: tuple[RunTask, ...]             # runs to process (their daily file exists)
    write_raw: frozenset[str]             # run_ids whose unfiltered outcome is (re)made
    hp_outputs: dict[str, str]            # run_id -> filtered output, for runs to filter
    settings: ExtractSettings
    hp: HighPassSettings
    keep_unfiltered: bool = True          # False: write_raw runs are classified, not written

    def failed(self, reason: str) -> list[dict]:
        rows = []
        for run in self.runs:
            row = {"run_id": run.run_id}
            if run.run_id in self.write_raw:
                row.update(status="failed", action="none", reason=reason)
            if run.run_id in self.hp_outputs:
                row.update(hp_status="failed", hp_action="none", hp_reason=reason,
                           **self.hp.manifest_fields())
            rows.append(row)
        return rows


class FilterSkipped(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


def true_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of every run of True values."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    return starts, np.flatnonzero(edges == -1) - starts


def read_section(task: SectionTask) -> pd.DataFrame:
    """Read the section from its daily files on the 20 Hz grid [start, end).

    Each file is read in pieces of at most max_block_minutes (bounds memory;
    values are the same as one long read). Rows of unavailable files are NaN.
    """
    s = task.settings
    step = pd.Timedelta(minutes=max(s.max_block_minutes, RUN_MINUTES))
    pieces = []
    for f in task.files:
        if not f.available:
            continue
        day = pd.Timestamp(f.day, tz="UTC")
        t, stop = max(task.start, day), min(task.end, day + pd.Timedelta(days=1))
        while t < stop:
            u = min(t + step, stop)
            piece = read_neon_turbulence(
                f.raw_file, t, u, site=s.site, position=s.position,
                include_densities=s.include_densities, mask_flagged=s.mask_flagged,
                mask_not_evaluated=s.mask_not_evaluated)
            if list(piece.columns) != s.columns():
                raise KeyError(f"expected columns {s.columns()}, got {list(piece.columns)}")
            pieces.append(piece)
            t = u
    grid = pd.date_range(task.start, task.end, freq=SAMPLE_PERIOD, inclusive="left", name="time")
    if not pieces:
        return pd.DataFrame(index=grid, columns=s.columns(), dtype=float)
    data = pd.concat(pieces)
    del pieces
    if not (data.index.is_monotonic_increasing and data.index.is_unique):
        raise ValueError("section pieces overlap or are out of order")
    if not data.index.equals(grid):
        data = data.reindex(grid)  # only rows of unavailable files are added
    return data


def column_diagnostics(missing: np.ndarray, filled: np.ndarray, absent: list[int],
                       columns: tuple[str, ...], dt: float) -> list[dict]:
    """Per-column missing-data counts from the original validity masks."""
    rows = []
    n = missing.shape[0]
    for j, col in enumerate(columns):
        _, lengths = true_runs(missing[:, j])
        n_missing = int(missing[:, j].sum())
        rows.append({
            "column": col, "n_expected": n, "n_valid": n - n_missing, "n_missing": n_missing,
            "n_absent_timestamps": absent[j], "n_filled": int(filled[:, j].sum()),
            "missing_fraction": round(n_missing / n, 6) if n else 1.0,
            "gap_events": len(lengths),
            "max_gap_s": round(float(lengths.max()) * dt, 3) if len(lengths) else 0.0,
        })
    return rows


def gap_fill(values: np.ndarray, missing: np.ndarray, index: pd.DatetimeIndex,
             hp: HighPassSettings) -> tuple[int, int, np.ndarray]:
    """Fill the working copy of a section within the configured limits.

    Returns (i0, i1, filled) where [i0, i1) is the part of the section that is
    filtered: edges without data in every column are trimmed (never
    extrapolated) if no longer than the gap limit. Raises FilterSkipped when
    a limit is exceeded; a long gap is never partly filled.
    """
    n, dt, limit = len(values), hp.dt_s, hp.max_gap_s
    fraction = missing.mean(axis=0)
    worst = int(np.argmax(fraction))
    if fraction[worst] > hp.max_missing_fraction:
        raise FilterSkipped("skipped_gaps", (
            f"{hp.columns[worst]} misses {fraction[worst]:.2%} of the section "
            f"(GAP_FILL_MAX_MISSING_FRACTION {hp.max_missing_fraction:.2%})"))

    all_valid = ~missing.any(axis=1)
    i0 = int(np.argmax(all_valid))
    i1 = n - int(np.argmax(all_valid[::-1]))
    for edge, count in (("start", i0), ("end", n - i1)):
        if count * dt > limit:
            raise FilterSkipped("skipped_gaps", (
                f"section {edge} has {count * dt:.2f} s without valid data in every filtered "
                f"column; edges are not extrapolated and at most GAP_FILL_MAX_GAP_SECONDS "
                f"({limit} s) is trimmed"))

    work = values[i0:i1]
    gaps = missing[i0:i1]
    for j, col in enumerate(hp.columns):  # all gaps are now interior; check them all first
        starts, lengths = true_runs(gaps[:, j])
        if len(lengths) and lengths.max() * dt > limit:
            k = int(np.argmax(lengths))
            raise FilterSkipped("skipped_gaps", (
                f"{col} has a {lengths[k] * dt:.2f} s gap at {index[i0 + starts[k]]:%H:%M:%S} UTC "
                f"(GAP_FILL_MAX_GAP_SECONDS {limit} s)"))
    for j in range(work.shape[1]):
        m = gaps[:, j]
        if not m.any():
            continue
        if hp.gap_fill_method == "interpolate":
            series = pd.Series(work[:, j], index=index[i0:i1])
            fill = series.interpolate(method=hp.interpolation_method, limit_area="inside").to_numpy()
            work[m, j] = fill[m]
        else:
            work[m, j] = work[~m, j].mean()
    if not np.isfinite(work).all():
        bad = [hp.columns[j] for j in range(work.shape[1]) if not np.isfinite(work[:, j]).all()]
        raise FilterSkipped("skipped_gaps", f"{bad} still contain non-finite values after gap filling")
    return i0, i1, work


def apply_filter(hp: HighPassSettings, signal: np.ndarray, column: str) -> np.ndarray:
    """Validate inputs and output of the configured filter function."""
    signal = np.array(signal, dtype=np.float64)  # a copy: the function may modify its input
    dt, cutoff = hp.dt_s, hp.cutoff_hz
    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError(f"{column}: filter input must be 1-D with >= 2 samples, got {signal.shape}")
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"invalid sampling interval dt={dt}")
    if not 0 < cutoff < 1 / (2 * dt):
        raise ValueError(f"cutoff {cutoff} Hz must satisfy 0 < cutoff < Nyquist {1 / (2 * dt)} Hz")
    if not np.isfinite(signal).all():
        raise ValueError(f"{column}: filter input contains non-finite values")
    out = np.asarray(hp.function(signal=signal, dt=dt, cutoff_freq=cutoff))
    if out.shape != signal.shape:
        raise ValueError(f"{column}: {hp.function_name} returned shape {out.shape}, "
                         f"expected {signal.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{column}: {hp.function_name} returned non-finite values")
    return out


def filter_section(task: SectionTask, data: pd.DataFrame, counts: dict[str, tuple[int, int]],
                   section_records: tuple[int, int], raw_rows: dict[str, dict]) -> dict[str, dict]:
    """Filter the section once and write the filtered runs; returns hp fields per run."""
    hp, s = task.hp, task.settings
    cols, dt = hp.columns, hp.dt_s
    n = len(data)
    sonic_cols = set(s.columns()[:len(SONIC_VARIABLES) + 1])
    instrument = [0 if c in sonic_cols else 1 for c in cols]  # 0 sonic, 1 IRGA
    values = data[list(cols)].to_numpy(dtype=np.float64, copy=True)  # working copy
    missing = ~np.isfinite(values)  # original validity, before any filling
    filled = np.zeros_like(missing)

    section_status = reason = None
    i0, i1, filtered = 0, 0, None
    unavailable = [f.day for f in task.files if not f.available]
    if unavailable:
        section_status, reason = "skipped_context", (
            f"daily file(s) {', '.join(unavailable)} needed for the section are not on disk "
            "(not downloaded with --no-download, after a failed download, or when the file's month "
            "holds no runs of this job; get it with neon_month.sh or a job covering that month, "
            "then re-run)")
    else:
        try:
            step = np.diff(data.index.asi8)
            if not (step == SAMPLE_PERIOD.value).all() or not np.isclose(
                    SAMPLE_PERIOD.total_seconds(), dt):
                raise ValueError(f"section timestamps are not a regular {dt} s grid")
            i0, i1, work = gap_fill(values, missing, data.index, hp)
            filled[i0:i1] = missing[i0:i1]
            filtered = np.empty_like(work)
            for j, col in enumerate(cols):  # once per column over the whole section
                filtered[:, j] = apply_filter(hp, work[:, j], col)
            del work
        except FilterSkipped as exc:
            section_status, reason = exc.status, str(exc)
            filled[:] = False
        except Exception as exc:  # noqa: BLE001 - bad filter function or settings
            section_status, reason = "failed", f"{type(exc).__name__}: {exc}"
            filled[:] = False

    section_rows = column_diagnostics(missing, filled, [n - section_records[k] for k in instrument],
                                      cols, dt)
    common = hp.manifest_fields() | {
        "hp_section_start_utc": iso(task.start), "hp_section_end_utc_exclusive": iso(task.end),
        "hp_section_samples": n,
        "hp_used_start_utc": data.index[i0].strftime(CSV_DATE_FORMAT) if filtered is not None else "",
        "hp_used_end_utc_exclusive": ((data.index[i1 - 1] + SAMPLE_PERIOD).strftime(CSV_DATE_FORMAT)
                                      if filtered is not None else ""),
        "hp_used_samples": i1 - i0 if filtered is not None else None,
        "section_max_missing_fraction": max(r["missing_fraction"] for r in section_rows),
        "section_max_gap_s": max(r["max_gap_s"] for r in section_rows),
        "section_filled_samples": int(filled.sum()),
    }

    results = {}
    for run in task.runs:
        if run.run_id not in task.hp_outputs:
            continue
        a = (run.start - task.start) // SAMPLE_PERIOD
        b = a + EXPECTED_SAMPLES
        raw = raw_rows[run.run_id]
        status, why, nbytes = section_status, reason, None
        means = dict(zip(data.columns, raw_means(data.iloc[a:b].to_numpy(dtype=np.float64))))
        run_missing = missing[a:b]
        run_fraction = run_missing.mean(axis=0)
        if raw["status"] == "failed":
            status, why = "failed", f"unfiltered extraction failed: {raw['reason']}"
        elif raw["status"] not in WRITTEN:
            status, why = "skipped_unfiltered", f"unfiltered run not written ({raw['status']})"
        elif status is None and not (i0 <= a and b <= i1):
            status, why = "skipped_gaps", "run overlaps a trimmed section edge"
        elif status is None and run_fraction.max() > hp.max_missing_fraction:
            j = int(np.argmax(run_fraction))
            status, why = "skipped_gaps", (f"{cols[j]} misses {run_fraction[j]:.2%} of the run "
                                           f"(GAP_FILL_MAX_MISSING_FRACTION {hp.max_missing_fraction:.2%})")
        elif status is None:
            try:
                sub = data.iloc[a:b]
                grid = pd.date_range(run.start, periods=EXPECTED_SAMPLES, freq=SAMPLE_PERIOD)
                if not sub.index.equals(grid):
                    raise ValueError("run is not on the section's 20 Hz grid")
                out = sub.copy()  # other columns, timestamps, and order unchanged
                out[list(cols)] = filtered[a - i0:b - i0]
                out.attrs = {
                    RAW_MEAN_ATTR: {c: (float(m) if np.isfinite(m) else None)
                                    for c, m in means.items()},
                    f"{RAW_MEAN_ATTR}_definition": RAW_MEAN_DEFINITION,
                }
                nbytes = write_atomic(out, Path(task.hp_outputs[run.run_id]), s.fmt)
                status, why = "filtered", (
                    f"filtered over {common['hp_used_start_utc']} to "
                    f"{common['hp_used_end_utc_exclusive']}; {int(filled[a:b].sum())} filled values "
                    f"in the run")
            except Exception as exc:  # noqa: BLE001
                status, why = "failed", f"{type(exc).__name__}: {exc}"
        run_filled = filled[a:b] if status == "filtered" else np.zeros_like(run_missing)
        run_rows = column_diagnostics(
            run_missing, run_filled, [EXPECTED_SAMPLES - counts[run.run_id][k] for k in instrument],
            cols, dt)
        results[run.run_id] = common | {
            "hp_status": status, "hp_reason": why,
            "hp_action": "written" if nbytes is not None else "none", "hp_output_bytes": nbytes,
            "run_max_missing_fraction": max(r["missing_fraction"] for r in run_rows),
            "run_max_gap_s": max(r["max_gap_s"] for r in run_rows),
            "run_filled_samples": int(run_filled.sum()),
            "hp_processed_at_utc": datetime.now(timezone.utc).strftime(ISO_UTC),
            "_hp_columns": ([r | {"scope": "run", "raw_mean": means[r["column"]]} for r in run_rows]
                            + [r | {"scope": "section"} for r in section_rows]),
        }
    return results


def extract_section(task: SectionTask) -> list[dict]:
    """Unfiltered and filtered runs of one local day's section. Never raises."""
    t0 = time.perf_counter()
    s = task.settings
    paths = {f.day: f.raw_file for f in task.files}
    by_file: dict[str, list[RunTask]] = {}  # runs per UTC daily file
    for run in task.runs:
        by_file.setdefault(run.start.strftime("%Y-%m-%d"), []).append(run)
    try:
        counts: dict[str, tuple[int, int]] = {}
        for day, runs in by_file.items():
            counts.update(count_records(DayTask(day, paths[day], tuple(runs), s)))
        section_records = np.zeros(2, dtype=np.int64)
        for f in task.files:
            if f.available:
                day = pd.Timestamp(f.day, tz="UTC")
                window = (max(task.start, day), min(task.end, day + pd.Timedelta(days=1)))
                section_records += count_intervals(f.raw_file, s, {"section": window})["section"]
        data = read_section(task)
    except Exception as exc:  # noqa: BLE001 - keep the unfiltered outputs going
        reason = (f"{type(exc).__name__}: {exc} (reading the section "
                  f"{', '.join(f.day for f in task.files)}; if a file is truncated or corrupt, "
                  "delete it and re-run to download it again)")
        rows = {r["run_id"]: r for r in task.failed(reason)}
        for day, runs in by_file.items():
            todo = tuple(r for r in runs if r.run_id in task.write_raw)
            if todo and task.keep_unfiltered:  # unfiltered runs as without filtering
                for row in extract_day(DayTask(day, paths[day], todo, s)):
                    rows[row["run_id"]].update(row)
        return list(rows.values())

    raw_rows: dict[str, dict] = {}
    rows: dict[str, dict] = {}
    for run in task.runs:
        write = run.run_id in task.write_raw
        try:
            row = export_run(data, run, counts[run.run_id], s, write=write and task.keep_unfiltered)
            if write and not task.keep_unfiltered and row["status"] in WRITTEN:
                row.update(action="not_kept",
                           reason=f"{row['reason']}; unfiltered file not kept (--no-keep-unfiltered)")
        except Exception as exc:  # noqa: BLE001
            row = failed_rows([run], f"{type(exc).__name__}: {exc}")[0]
        raw_rows[run.run_id] = row
        rows[run.run_id] = dict(row) if write else {"run_id": run.run_id}
    section_counts = (int(section_records[0]), int(section_records[1]))
    for rid, hp_row in filter_section(task, data, counts, section_counts, raw_rows).items():
        rows[rid].update(hp_row)
    del data
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    for row in rows.values():
        row.update(task_seconds=elapsed, worker_maxrss_mb=round(_maxrss_mb()),
                   processed_at_utc=datetime.now(timezone.utc).strftime(ISO_UTC))
    return list(rows.values())


def run_task(task: DayTask | SectionTask) -> list[dict]:
    return extract_section(task) if isinstance(task, SectionTask) else extract_day(task)


# ---------------------------------------------------------------------------
# Downloads (neon_month.sh, one call per month)
#
# Each month is one neon_month.sh call (its own resumable loop over days).
# Up to --download-workers months download at once in a thread pool, at most
# --prefetch-months ahead of the month being extracted. A lock file per
# site/month in the raw directory makes jobs that need the same month wait
# for each other instead of writing the same files.
# ---------------------------------------------------------------------------

_ACTIVE_PROCS: set[subprocess.Popen] = set()


def lock_file(handle, path: Path, *, wait: bool, waiting_msg: str = "") -> bool:
    """flock `handle`; return False if it is held elsewhere and `wait` is False.

    On filesystems without flock support (some network/FUSE mounts) this only
    logs a warning and returns True.
    """
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno not in (errno.EAGAIN, errno.EACCES):
            log.warning("Cannot lock %s (%s); make sure no other job uses it", path, exc)
            return True
    if not wait:
        return False
    if waiting_msg:
        log.info(waiting_msg)
    fcntl.flock(handle, fcntl.LOCK_EX)
    return True


def month_files(raw_dir: Path, site: str, domain: str, month: str) -> set[Path]:
    return set(raw_dir.glob(daily_filename(site, domain, f"{month}-??")))


def download_month(site: str, domain: str, month: str, raw_dir: Path) -> None:
    """Run neon_month.sh for one month, streaming its output to the log."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    lock_path = raw_dir / f".neon_month_{site}_{month}.lock"
    cmd = ["bash", str(MONTH_SCRIPT), site, domain, month, str(raw_dir.resolve())]
    with open(lock_path, "w") as lock:
        lock_file(lock, lock_path, wait=True,
                  waiting_msg=f"[{month}] Another process is downloading this month; waiting")
        log.info("[%s] Downloading month with %s", month, MONTH_SCRIPT.name)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, start_new_session=True)
        _ACTIVE_PROCS.add(proc)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    level = logging.DEBUG if line.startswith("[skip]") else logging.INFO
                    log.log(level, "[%s] %s", month, line)
            returncode = proc.wait()
        finally:
            _ACTIVE_PROCS.discard(proc)
    if returncode != 0:
        raise RuntimeError(f"{MONTH_SCRIPT.name} exited with code {returncode} for {month}")


def stop_downloads() -> None:
    for proc in list(_ACTIVE_PROCS):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


class Downloader:
    """Run month downloads in a bounded thread pool (or inline when serial)."""

    def __init__(self, site: str, domain: str, raw_dir: Path, workers: int):
        self.site, self.domain, self.raw_dir = site, domain, raw_dir
        self.pool = cf.ThreadPoolExecutor(workers, thread_name_prefix="dl") if workers > 0 else None
        self.futures: dict[str, cf.Future] = {}
        self.preexisting: dict[str, set[Path]] = {}
        self.finished: dict[str, str | None] = {}

    def start(self, month: str) -> None:
        if month in self.preexisting:
            return
        self.preexisting[month] = month_files(self.raw_dir, self.site, self.domain, month)
        if self.pool is not None:
            self.futures[month] = self.pool.submit(
                download_month, self.site, self.domain, month, self.raw_dir)

    def finish(self, month: str) -> str | None:
        """Wait for a month's download; return an error message or None."""
        if month in self.finished:  # already waited for (e.g. as buffer of an earlier month)
            return self.finished[month]
        self.start(month)
        error = None
        try:
            if self.pool is not None:
                self.futures.pop(month).result()
            else:
                download_month(self.site, self.domain, month, self.raw_dir)
        except Exception as exc:  # noqa: BLE001
            log.error("[%s] Download failed: %s", month, exc)
            error = str(exc)
        self.finished[month] = error
        return error

    def shutdown(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        stop_downloads()


def download_only(records: dict[str, dict], in_scope: list[str], site: str, domain: str,
                  raw_dir: Path, workers: int, extra_files: dict[str, str] | None = None) -> int:
    """Download every month with a missing daily file in scope; no extraction.

    extra_files (day -> path) are buffer files for filtering; they count only
    if their month also holds runs in scope (whole months are downloaded).
    """
    run_months = {records[r]["month"] for r in in_scope}
    extra = {d: p for d, p in (extra_files or {}).items() if d[:7] in run_months}

    def missing() -> list[str]:
        return sorted({records[r]["day"] for r in in_scope
                       if not Path(records[r]["raw_file"]).is_file()}
                      | {d for d, p in extra.items() if not Path(p).is_file()})

    months = sorted({day[:7] for day in missing()})
    log.info("Download only: %d months with missing daily files, %s at a time: %s",
             len(months), workers or 1, ", ".join(months) or "none")
    downloader = Downloader(site, domain, raw_dir, workers)
    try:
        for month in months:
            downloader.start(month)
        for month in months:
            downloader.finish(month)
    finally:
        downloader.shutdown()
    still_missing = missing()
    if still_missing:
        log.warning("%d needed daily files are still missing: %s", len(still_missing),
                    ", ".join(still_missing))
        return 2
    log.info("All needed daily files are on disk")
    return 0


# ---------------------------------------------------------------------------
# Manifest, settings, and resume
# ---------------------------------------------------------------------------

MANIFEST_COLUMNS = [
    "run_id", "site", "month", "day", "start_utc", "end_utc_exclusive", "start_local",
    *SELECTION_COLUMNS,
    "status", "reason", "action", "raw_file", "output_path", "output_bytes",
    "expected_samples", "n_samples", "sonic_records", "irga_records",
    "n_valid", "n_valid_sonic", "n_valid_irga", "valid_fraction", "max_gap_s",
    "settings_hash", "processed_at_utc", "task_seconds", "worker_maxrss_mb",
]


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


# Fields describing one processing outcome; cleared before a new outcome is recorded.
RESULT_COLUMNS = [c for c in MANIFEST_COLUMNS[MANIFEST_COLUMNS.index("status"):]
                  if c not in ("raw_file", "output_path", "expected_samples")]

INTEGER_COLUMNS = ["output_bytes", "expected_samples", "n_samples", "sonic_records",
                   "irga_records", "n_valid", "n_valid_sonic", "n_valid_irga", "worker_maxrss_mb"]

# High-pass columns, added only once filtering has been used for this site/year.
# Section values are for the local day's requested section; "used" is the part
# filtered after trimming edges without data. Per-column details are in the
# companion {SITE}_{YEAR}_highpass_columns.csv (HP_COLUMN_STATS).
HP_PLAN_COLUMNS = ["hp_local_day", "hp_output_path"]
HP_RESULT_COLUMNS = [
    "hp_status", "hp_reason", "hp_action", "hp_output_bytes", "hp_settings_hash",
    "hp_function", "hp_cutoff_hz", "hp_dt_s", "hp_columns", "hp_buffer_minutes",
    "hp_section_start_utc", "hp_section_end_utc_exclusive", "hp_section_samples",
    "hp_used_start_utc", "hp_used_end_utc_exclusive", "hp_used_samples",
    "gap_fill_method", "gap_fill_interpolation_method", "gap_fill_max_gap_s",
    "gap_fill_max_missing_fraction",
    "run_max_missing_fraction", "run_max_gap_s", "run_filled_samples",
    "section_max_missing_fraction", "section_max_gap_s", "section_filled_samples",
    "hp_processed_at_utc",
]
HP_INTEGER_COLUMNS = ["hp_output_bytes", "hp_section_samples", "hp_used_samples",
                      "run_filled_samples", "section_filled_samples"]
HP_COLUMN_STATS = ["run_id", "hp_settings_hash", "scope", "column", "n_expected", "n_valid",
                   "n_missing", "n_absent_timestamps", "n_filled", "missing_fraction",
                   "gap_events", "max_gap_s", "raw_mean"]


def highpass_columns_path(manifest_path: Path) -> Path:
    return manifest_path.with_name(manifest_path.name.replace("_manifest.csv", "_highpass_columns.csv"))


def write_manifest(path: Path, records: dict[str, dict]) -> None:
    has_hp = any("hp_status" in rec for rec in records.values())
    columns = MANIFEST_COLUMNS + (HP_PLAN_COLUMNS + HP_RESULT_COLUMNS if has_hp else [])
    df = pd.DataFrame(list(records.values())).reindex(columns=columns)
    df["expected_samples"] = EXPECTED_SAMPLES
    for col in INTEGER_COLUMNS + (HP_INTEGER_COLUMNS if has_hp else []):
        # keep counts as integers despite empty (pending) rows
        df[col] = pd.to_numeric(df[col].replace("", None)).round().astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, df.to_csv(index=False))
    if has_hp:
        rows = [{"run_id": rid, "hp_settings_hash": rec.get("hp_settings_hash"), **row}
                for rid, rec in records.items() for row in rec.get("_hp_columns") or ()]
        write_text_atomic(highpass_columns_path(path),
                          pd.DataFrame(rows, columns=HP_COLUMN_STATS).to_csv(index=False))


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    records = {row["run_id"]: row for row in df.to_dict("records")}
    stats_path = highpass_columns_path(path)
    if stats_path.is_file():
        stats = pd.read_csv(stats_path, dtype=str, keep_default_na=False)
        for rid, group in stats.groupby("run_id", sort=False):
            if rid in records:
                records[rid]["_hp_columns"] = group.drop(
                    columns=["run_id", "hp_settings_hash"]).to_dict("records")
    return records


def _as_int(value: object) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def plan_action(record: dict, previous: dict | None, fingerprint: str, overwrite: bool,
                keep_unfiltered: bool = True) -> str:
    """Decide what to do with one run: 'reuse', 'extract', or 'conflict'.

    An output is trusted only if the manifest records it as written with the
    same settings and the same size. A file the manifest does not record as
    written (e.g. finished just as an earlier job was killed) is re-extracted.
    A recorded output made with different settings is never replaced unless
    `overwrite` is set. Without kept unfiltered files, only the recorded
    classification of the run is reused.
    """
    status = previous.get("status") if previous else None
    prev_hash = previous.get("settings_hash") if previous else None
    if not keep_unfiltered:
        done = prev_hash == fingerprint and status in (*WRITTEN, "skipped_incomplete")
        return "reuse" if done else "extract"
    out = Path(record["output_path"])
    if prev_hash == fingerprint:
        if status in WRITTEN and out.is_file() \
                and out.stat().st_size == _as_int(previous.get("output_bytes")):
            return "reuse"
        if status == "skipped_incomplete" and not out.exists():
            return "reuse"
    elif status in (*WRITTEN, "conflict") and prev_hash and out.exists() and not overwrite:
        return "conflict"
    return "extract"


def has_raw_means(previous: dict) -> bool:
    """True if the manifest recorded the raw run means of every filtered column."""
    rows = [r for r in previous.get("_hp_columns") or () if r.get("scope") == "run"]
    return bool(rows) and all(r.get("raw_mean") not in (None, "") for r in rows)


def plan_hp_action(record: dict, previous: dict | None, hp_fingerprint: str, raw_action: str,
                   overwrite: bool) -> str:
    """Decide what to do with a run's filtered output: 'reuse', 'extract',
    'conflict', or 'blocked' (its unfiltered output is in conflict).

    Same rules as plan_action, checked separately for the filtered file.
    Outcomes in HP_DONE are reused only together with the unfiltered run.
    """
    if raw_action == "conflict":
        return "blocked"
    out = Path(record["hp_output_path"])
    status = previous.get("hp_status") if previous else None
    prev_hash = previous.get("hp_settings_hash") if previous else None
    if prev_hash == hp_fingerprint:
        if raw_action == "reuse":
            # files filtered before RAW_MEAN_ATTR existed are rewritten (same values)
            if status == "filtered" and out.is_file() and has_raw_means(previous) \
                    and out.stat().st_size == _as_int(previous.get("hp_output_bytes")):
                return "reuse"
            if status in ("skipped_gaps", "skipped_unfiltered") and not out.exists():
                return "reuse"
    elif status in ("filtered", "conflict") and prev_hash and out.exists() and not overwrite:
        return "conflict"
    return "extract"


def write_settings(year_dir: Path, info: dict) -> Path:
    path = year_dir / f"settings_{info['settings_hash']}.json"
    year_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(info, indent=2, default=str))
    return path


def units() -> dict[str, str]:
    result = {"time": "UTC; start of each 50 ms sample; ISO 8601 with Z"}
    result.update({s.output: s.output_unit or "" for s in SONIC_VARIABLES})
    result["sonic_temperature_C"] = "degC"
    result.update({s.output: s.output_unit or "" for s in IRGA_VARIABLES})
    return result


class YearLock:
    """Advisory lock so two jobs do not process the same site/year at once."""

    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "w")
        if not lock_file(self.handle, self.path, wait=False):
            self.handle.close()
            raise SystemExit(f"Another process holds {self.path}; is a job for this "
                             "site/year already running?")
        return self

    def __exit__(self, *exc):
        self.handle.close()


def remove_stale_temporaries(directory: Path, pattern: str = ".*.tmp-*", recursive: bool = True) -> None:
    for tmp in (directory.rglob(pattern) if recursive else directory.glob(pattern)):
        log.info("Removing interrupted write %s", tmp)
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Resources and memory safety
#
# No per-process hard limit (RLIMIT_AS/RLIMIT_DATA) is set: when an allocation
# fails, the HDF5 library segfaults rather than raising MemoryError, so the
# worker dies either way. Instead:
#   1. Workers and read-block length are sized so the estimated peak fits the
#      budget: --max-memory-gb, else the memory free at start, capped by any
#      cgroup limit (which is how batch schedulers enforce --mem).
#   2. A task is started only when the memory free right now fits one more
#      worker; otherwise the pool waits for running tasks to finish.
#   3. If a worker dies anyway (e.g. killed by the OOM killer), the pool is
#      rebuilt with half the workers and the interrupted days are retried with
#      30-min reads, up to MAX_TASK_ATTEMPTS times.
# ---------------------------------------------------------------------------

GIB = 1024**3
MAX_TASK_ATTEMPTS = 3
RUN_MINUTES = int(RUN_LENGTH / pd.Timedelta(minutes=1))


def estimate_worker_gb(max_block_minutes: int) -> float:
    return (WORKER_BASE_MB + WORKER_MB_PER_HOUR * max_block_minutes / 60) / 1024


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
        return None if text in ("", "max") else int(text)
    except (OSError, ValueError):
        return None


def _inactive_file_bytes(directory: Path) -> int:
    """Reclaimable page cache charged to a cgroup (not real memory pressure)."""
    try:
        for line in (directory / "memory.stat").read_text().splitlines():
            key, value = line.split()
            if key == "inactive_file":
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def cgroup_available_bytes() -> int | None:
    """Bytes left under the tightest memory cgroup limit (v1 or v2), or None."""
    try:
        entries = [line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()]
    except OSError:
        return None
    v1 = [rel for _, ctrl, rel in entries if "memory" in ctrl.split(",")]
    v2 = [rel for hid, _, rel in entries if hid == "0"]
    if v1:
        root, limit_names, usage_name, rel = (Path("/sys/fs/cgroup/memory"),
                                              ("memory.limit_in_bytes",), "memory.usage_in_bytes", v1[0])
    elif v2:
        root, limit_names, usage_name, rel = (Path("/sys/fs/cgroup"),
                                              ("memory.max", "memory.high"), "memory.current", v2[0])
    else:
        return None

    best = None
    directory = root / rel.strip("/")
    while True:  # a limit on any ancestor (e.g. the batch job) applies too
        limits = [v for name in limit_names
                  if (v := _read_int(directory / name)) is not None and v < 1 << 60]
        if limits:
            used = (_read_int(directory / usage_name) or 0) - _inactive_file_bytes(directory)
            free = min(limits) - max(used, 0)
            best = free if best is None else min(best, free)
        if directory == root or root not in directory.parents:
            break
        directory = directory.parent
    return best


def memory_available_bytes() -> int:
    """Memory that can still be used: MemAvailable, capped by cgroup limits."""
    candidates = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    except OSError:
        pass
    if (cgroup := cgroup_available_bytes()) is not None:
        candidates.append(cgroup)
    return min(candidates) if candidates else 1 << 62


@dataclass(frozen=True)
class Resources:
    workers: int          # extraction processes; 0 = serial (in this process)
    block_minutes: int    # longest span read from a daily file at once
    worker_gb: float      # estimated peak memory of one extraction worker
    budget_gb: float
    budget_source: str

    def describe(self) -> str:
        who = "serial" if self.workers == 0 else f"{self.workers} workers"
        return (f"extraction {who} x ~{self.worker_gb:.2f} GB, reads <= {self.block_minutes} min; "
                f"memory budget {self.budget_gb:.1f} GB ({self.budget_source})")


def plan_resources(args: argparse.Namespace, extra_gb: float = 0.0) -> Resources:
    """Choose workers and read length that fit the CPU and memory budget.

    extra_gb is added to the per-worker estimate (high-pass sections)."""
    if args.max_memory_gb:
        budget, source = args.max_memory_gb, "--max-memory-gb"
        cgroup = cgroup_available_bytes()
        if cgroup is not None and cgroup / GIB < budget:
            log.warning("--max-memory-gb %.1f exceeds the %.1f GB left under this job's cgroup "
                        "memory limit; using %.1f GB", budget, cgroup / GIB, cgroup / GIB)
            budget, source = cgroup / GIB, "cgroup limit (below --max-memory-gb)"
    else:
        budget, source = memory_available_bytes() / GIB, "free at start, incl. cgroup limits"
    usable = budget - PARENT_MB / 1024
    block = args.max_block_minutes

    def per_worker(minutes: int) -> float:
        return args.worker_memory_gb or estimate_worker_gb(minutes) + extra_gb

    if usable < per_worker(block) and block > RUN_MINUTES:
        log.warning("Memory budget %.1f GB is too small for %d-min reads (~%.2f GB); "
                    "using %d-min reads", budget, block, per_worker(block), RUN_MINUTES)
        block = RUN_MINUTES
    if usable < per_worker(block):
        if args.max_memory_gb:
            raise SystemExit(f"--max-memory-gb {budget} cannot fit one worker "
                             f"(~{per_worker(block):.2f} GB plus ~{PARENT_MB} MB for this process)")
        log.warning("Only %.1f GB free; one worker needs ~%.2f GB. Continuing with one worker",
                    budget, per_worker(block))
    if args.serial:
        return Resources(0, block, per_worker(block), budget, source)

    workers = args.workers
    cpus = len(os.sched_getaffinity(0))
    if workers > cpus:
        log.warning("--workers %d exceeds the %d CPUs available to this process; using %d",
                    workers, cpus, cpus)
        workers = cpus
    fit = max(1, int(usable // per_worker(block)))
    if fit < workers:
        log.warning("Memory budget %.1f GB (%s) fits %d workers of ~%.2f GB; using %d",
                    budget, source, fit, per_worker(block), fit)
        workers = fit
    return Resources(workers, block, per_worker(block), budget, source)


def failed_rows(runs, reason: str) -> list[dict]:
    return [{"run_id": r.run_id, "status": "failed", "action": "none", "reason": reason}
            for r in runs]


class Extractor:
    """Run day tasks in a bounded process pool with memory backpressure and
    recovery from dead workers (see the section comment above)."""

    def __init__(self, workers: int, worker_bytes: float):
        self.workers = workers
        self.worker_bytes = worker_bytes
        self.small_reads = False  # set after a worker died: all later tasks use 30-min reads
        self.pool: cf.ProcessPoolExecutor | None = None

    def _submit(self, task: DayTask | SectionTask) -> cf.Future:
        if self.small_reads:
            task = replace(task, settings=replace(task.settings, max_block_minutes=RUN_MINUTES))
        if self.pool is None:
            self.pool = cf.ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"),
                                               max_tasks_per_child=MAX_TASKS_PER_CHILD)
        return self.pool.submit(run_task, task)

    def run(self, tasks: list, on_result: Callable[[DayTask | SectionTask, list[dict]], None]) -> None:
        if self.workers == 0:
            for task in tasks:
                on_result(task, run_task(task))
            return

        queue = deque((task, 1) for task in tasks)
        in_flight: dict[cf.Future, tuple[DayTask | SectionTask, int]] = {}
        throttled = False
        while queue or in_flight:
            while queue and len(in_flight) < self.workers:
                free = memory_available_bytes()
                if free < self.worker_bytes:
                    if in_flight:
                        if not throttled:
                            log.warning("Only %.2f GB free (~%.2f GB per task); waiting for running "
                                        "tasks before starting more", free / GIB, self.worker_bytes / GIB)
                        throttled = True
                        break
                    log.warning("Only %.2f GB free (~%.2f GB per task); starting one task anyway",
                                free / GIB, self.worker_bytes / GIB)
                throttled = False
                task, attempt = queue.popleft()
                in_flight[self._submit(task)] = (task, attempt)

            done, _ = cf.wait(in_flight, timeout=15, return_when=cf.FIRST_COMPLETED)
            crashed: list[tuple[DayTask, int, BaseException]] = []

            def collect(future: cf.Future) -> None:
                task, attempt = in_flight.pop(future)
                try:
                    results = future.result()
                except Exception as exc:  # BrokenProcessPool: a worker process died
                    crashed.append((task, attempt, exc))
                else:
                    on_result(task, results)

            for future in done:
                collect(future)
            if crashed:  # a dead worker breaks the whole pool: settle every running task
                for future in cf.as_completed(list(in_flight)):
                    collect(future)
                self._recover(crashed, queue, on_result)

    def _recover(self, crashed, queue: deque, on_result) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        self.workers = max(1, self.workers // 2)
        self.small_reads = True
        self.worker_bytes = min(self.worker_bytes, estimate_worker_gb(RUN_MINUTES) * GIB)
        log.error("A worker process died (%s), most likely killed for using too much memory. "
                  "Retrying %d day(s); from now on %d worker(s) and %d-min reads",
                  crashed[0][2], len(crashed), self.workers, RUN_MINUTES)
        for task, attempt, exc in reversed(crashed):
            if attempt >= MAX_TASK_ATTEMPTS:
                on_result(task, task.failed((
                    f"worker process died {attempt} times ({type(exc).__name__}); likely out of "
                    "memory: lower --workers or --max-block-minutes, or raise the memory limit")))
            else:
                queue.appendleft((task, attempt + 1))  # _submit applies the 30-min reads

    def shutdown(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


# ---------------------------------------------------------------------------
# High-pass planning (parent process)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HighPassPlan:
    settings: HighPassSettings
    fingerprint: str
    sections: dict[str, dict]       # local day -> requested section (plan_sections)
    raw_actions: dict[str, str]     # run_id -> plan_action result
    hp_actions: dict[str, str]      # run_id -> plan_hp_action result


def plan_sections(records: dict[str, dict], buffer_minutes: int, site: str, domain: str,
                  raw_dir: Path) -> dict[str, dict]:
    """Requested filtering section of every local day with selected runs.

    Built from all selected runs of the day (not only those in --months,
    --days, or --max-runs scope), so a run's filtered values do not depend on
    which runs a job processes.
    """
    buffer = pd.Timedelta(minutes=buffer_minutes)
    by_day: dict[str, list[dict]] = {}
    for rec in records.values():
        by_day.setdefault(rec["hp_local_day"], []).append(rec)
    sections = {}
    for local_day, recs in by_day.items():
        start = min(pd.Timestamp(r["start_utc"]) for r in recs) - buffer
        end = max(pd.Timestamp(r["end_utc_exclusive"]) for r in recs) + buffer
        utc_days = pd.date_range(start.floor("D"), (end - SAMPLE_PERIOD).floor("D"), freq="D")
        sections[local_day] = {
            "start": start, "end": end,
            "month": min(r["month"] for r in recs),
            "files": [(d.strftime("%Y-%m-%d"), str(raw_dir / daily_filename(site, domain,
                                                                            d.strftime("%Y-%m-%d"))))
                      for d in utc_days],
        }
    return sections


def make_high_pass_settings(args: argparse.Namespace, settings: ExtractSettings,
                            function: Callable[..., np.ndarray], outdir: Path) -> HighPassSettings:
    """Validate the high-pass configuration and freeze it for the workers."""
    dt = HIGH_PASS_DT_S
    if not np.isclose(dt, SAMPLE_PERIOD.total_seconds()):
        raise SystemExit(f"HIGH_PASS_DT_S {dt} s does not match the {SAMPLE_PERIOD} sample grid")
    cutoff = args.high_pass_cutoff_hz
    if not 0 < cutoff < 1 / (2 * dt):
        raise SystemExit(f"--high-pass-cutoff-hz {cutoff} must satisfy 0 < cutoff < "
                         f"{1 / (2 * dt)} Hz (Nyquist for dt = {dt} s)")
    available = settings.columns()
    if args.high_pass_columns is None:
        columns = [c for c in available if c in HIGH_PASS_ELIGIBLE_COLUMNS]
    else:
        requested = list(args.high_pass_columns)
        unknown = [c for c in requested if c not in available]
        ineligible = [c for c in requested if c in available and c not in HIGH_PASS_ELIGIBLE_COLUMNS]
        if unknown or ineligible or len(set(requested)) != len(requested) or not requested:
            raise SystemExit(
                f"--high-pass-columns {requested}: unknown {unknown}, not eligible {ineligible}. "
                f"The run files have {available}; eligible: {list(HIGH_PASS_ELIGIBLE_COLUMNS)}")
        columns = [c for c in available if c in requested]  # file order
    if not callable(function):
        raise SystemExit(f"HIGH_PASS_FILTER_FUNCTION {function!r} is not callable")
    name = getattr(function, "__qualname__", repr(function))
    module = getattr(function, "__module__", "")
    if module not in ("", "__main__", __name__):
        name = f"{module}.{name}"
    try:
        digest = hashlib.sha1(inspect.getsource(function).encode()).hexdigest()[:12]
    except (OSError, TypeError):
        digest = ""
    if not args.serial:
        try:
            pickle.dumps(function)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"HIGH_PASS_FILTER_FUNCTION {name} cannot be sent to worker processes "
                             f"({exc}); use a module-level function or --serial") from exc
    if args.gap_fill_method == "interpolate":
        probe = pd.Series([1.0, np.nan, 3.0],
                          index=pd.date_range("2024-01-01", periods=3, freq=SAMPLE_PERIOD, tz="UTC"))
        try:
            probe.interpolate(method=args.gap_fill_interpolation_method, limit_area="inside")
        except (ValueError, TypeError, ImportError) as exc:
            raise SystemExit(f"--gap-fill-interpolation-method "
                             f"{args.gap_fill_interpolation_method!r} does not work: {exc}") from exc
    return HighPassSettings(
        outdir=str(outdir), cutoff_hz=float(cutoff), buffer_minutes=args.high_pass_buffer_minutes,
        columns=tuple(columns), function=function, function_name=name, function_digest=digest,
        dt_s=dt, gap_fill_method=args.gap_fill_method,
        interpolation_method=args.gap_fill_interpolation_method,
        max_gap_s=args.gap_fill_max_gap_seconds,
        max_missing_fraction=args.gap_fill_max_missing_fraction)


def report_hp_dry_run(records: dict[str, dict], in_scope: list[str], hp_actions: dict[str, str],
                      sections: dict[str, dict], tz: str) -> None:
    days = sorted({records[rid]["hp_local_day"] for rid in in_scope
                   if hp_actions.get(rid) == "extract"})
    if not days:
        print("\nHigh-pass: nothing to filter in scope.")
        return
    hours = pd.Series([(sections[d]["end"] - sections[d]["start"]) / pd.Timedelta(hours=1)
                       for d in days])
    run_files = {records[rid]["raw_file"] for rid in in_scope}
    extra = {p for d in days for _, p in sections[d]["files"]} - run_files
    counts = pd.Series(list(hp_actions.values())).value_counts()
    print(f"\nHigh-pass: {counts.get('extract', 0)} runs to filter on {len(days)} local-day sections "
          f"({hours.min():.1f}-{hours.max():.1f} h, median {hours.median():.1f} h); "
          f"{counts.get('reuse', 0)} reused, {counts.get('conflict', 0)} conflicts.")
    first = sections[days[0]]
    print(f"  e.g. local day {days[0]}: section {first['start'].strftime(ISO_UTC)} to "
          f"{first['end'].strftime(ISO_UTC)} ({first['start'].tz_convert(tz):%H:%M} to "
          f"{first['end'].tz_convert(tz):%H:%M} local)")
    if extra:
        on_disk = sum(Path(p).is_file() for p in extra)
        print(f"  {len(extra)} daily files are needed only as buffer; {on_disk} on disk "
              "(downloaded only if their month also holds runs in this job)")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def scope_days(year: int, days: list[str] | None) -> set[str] | None:
    """Parse --days entries (UTC dates of run starts, YYYY-MM-DD)."""
    if not days:
        return None
    for day in days:
        try:
            ok = pd.Timestamp(day).year == year and re.fullmatch(r"\d{4}-\d\d-\d\d", day)
        except ValueError:
            ok = False
        if not ok:
            raise SystemExit(f"--days entry {day!r} is not a date of {year} (use YYYY-MM-DD)")
    return set(days)


def scope_months(year: int, months: list[str] | None) -> set[str] | None:
    if not months:
        return None
    """Parse --months entries: 2, 2024-02, or a range such as 3-6."""
    result = set()
    for item in months:
        if match := re.fullmatch(r"(\d{1,2})-(\d{1,2})", item):
            numbers = range(int(match.group(1)), int(match.group(2)) + 1)
        elif item.isdigit():
            numbers = [int(item)]
        elif re.fullmatch(rf"{year}-\d\d", item):
            numbers = [int(item[5:])]
        else:
            numbers = []
        if not numbers or not all(1 <= n <= 12 for n in numbers):
            raise SystemExit(f"--months entry {item!r} is not a month of {year} "
                             f"(use 2, {year}-02, or a range like 3-6)")
        result.update(f"{year}-{n:02d}" for n in numbers)
    return result


def report_dry_run(records: dict[str, dict], in_scope: list[str], actions: dict[str, str],
                   on_disk: dict[str, int], outdir: Path, plan_csv: Path | None,
                   keep_unfiltered: bool = True) -> None:
    """Print what a real run would do; on_disk = raw daily files present per month."""
    rows = [records[rid] | {"planned_action": actions[rid]} for rid in in_scope]
    plan = pd.DataFrame(rows)
    if plan.empty:
        log.info("Dry run: no runs in scope")
        return
    plan["raw_present"] = [Path(p).is_file() for p in plan["raw_file"]]

    print(f"\n{'month':8} {'runs':>5} {'days':>5} {'raw days':>9} {'download':>9} "
          f"{'reuse':>6} {'extract':>8} {'conflict':>9}")
    total_dl = 0
    for month, g in plan.groupby("month"):
        days = g.drop_duplicates("day")
        present = int(days["raw_present"].sum())
        need_dl = present < len(days)
        if need_dl:
            n_days = pd.Period(month, freq="M").days_in_month
            total_dl += (n_days - on_disk.get(month, 0)) * RAW_DAY_BYTES
        counts = g["planned_action"].value_counts()
        print(f"{month:8} {len(g):5d} {len(days):5d} {present:4d}/{len(days):<4d} "
              f"{'yes' if need_dl else 'no':>9} {counts.get('reuse', 0):6d} "
              f"{counts.get('extract', 0):8d} {counts.get('conflict', 0):9d}")
    n_extract = int((plan["planned_action"] == "extract").sum())
    print(f"\n{len(plan)} runs in scope, {plan['day'].nunique()} daily files, "
          f"{plan['month'].nunique()} months.")
    print(f"Downloads needed: ~{total_dl / 1e9:.1f} GB of raw files (whole months via neon_month.sh).")
    if keep_unfiltered:
        print(f"New outputs: {n_extract} files, ~{n_extract * CSV_RUN_BYTES / 1e9:.1f} GB as CSV, "
              f"under {outdir}")
    else:
        print(f"Unfiltered runs: {n_extract} to classify, not kept (--no-keep-unfiltered); "
              f"manifests under {outdir}")
    print("First planned runs:")
    for _, row in plan.head(5).iterrows():
        print(f"  {row['start_utc']}  paraStbl={row['paraStbl']:+.4f}  {row['planned_action']:8} "
              f"{row['output_path'] or row.get('hp_output_path', '')}")
    if plan_csv:
        plan.to_csv(plan_csv, index=False)
        print(f"Full plan written to {plan_csv}")


def run(args: argparse.Namespace) -> int:
    site, year = args.site, args.year
    outdir, raw_dir = args.outdir.resolve(), args.raw_dir.resolve()
    year_dir = outdir / site / str(year)
    manifest_path = year_dir / f"{site}_{year}_manifest.csv"

    selection = selection_config(args)
    hp_outdir = args.high_pass_outdir.resolve() if args.high_pass else None
    if hp_outdir is not None and hp_outdir == outdir:
        raise SystemExit("--high-pass-outdir must differ from --outdir: filtered runs use the same "
                         "file names as the unfiltered ones and would overwrite them")
    keep_unfiltered, flat = args.keep_unfiltered, args.high_pass_flat
    download_workers = 0 if args.serial else args.download_workers
    prefetch = download_workers if args.prefetch_months is None else args.prefetch_months

    stats = load_footprint(year, site, args.flux_dir, args.flux_savepath,
                           download=not args.no_flux_download, cleanup=args.flux_cleanup,
                           csv_path=args.flux_csv)
    selected = select_runs(stats, selection)
    domain = args.domain or infer_domain(site, raw_dir, args.flux_savepath,
                                         allow_network=not args.no_download)
    records = build_plan(selected, site, domain, raw_dir, outdir, args.format, selection.timezone)
    sections: dict[str, dict] = {}
    if hp_outdir is not None:
        for rec in records.values():
            if not keep_unfiltered:
                rec["output_path"] = ""  # no unfiltered file
            rec["hp_local_day"] = rec["start_local"][:10]  # local date of the run start
            rec["hp_output_path"] = str(run_output_path(hp_outdir, site, pd.Timestamp(rec["start_utc"]),
                                                        args.format, flat))
            if rec["hp_output_path"] == rec["output_path"]:
                raise SystemExit(f"Filtered and unfiltered output paths coincide: {rec['output_path']}")
            rec.update(hp_status="pending", hp_reason="not processed yet")
        sections = plan_sections(records, args.high_pass_buffer_minutes, site, domain, raw_dir)

    longest = max((sec["end"] - sec["start"] for sec in sections.values()), default=pd.Timedelta(0))
    resources = plan_resources(args, extra_gb=HP_WORKER_MB_PER_SECTION_HOUR / 1024
                               * longest / pd.Timedelta(hours=1))
    settings = ExtractSettings(
        site=site, position=args.position, include_densities=args.densities,
        mask_flagged=args.mask_flagged, mask_not_evaluated=args.mask_not_evaluated,
        min_valid_fraction=args.min_valid_fraction, incomplete=args.incomplete,
        fmt=args.format, max_block_minutes=resources.block_minutes)
    fingerprint = settings.fingerprint()
    hp = (make_high_pass_settings(args, settings, HIGH_PASS_FILTER_FUNCTION, hp_outdir)
          if hp_outdir is not None else None)
    hp_fingerprint = hp.fingerprint(fingerprint) if hp else ""

    previous = read_manifest(manifest_path)
    kept = [rid for rid, rec in previous.items() if rec.get("output_bytes")]
    if not keep_unfiltered and kept:
        raise SystemExit(
            f"{manifest_path} records {len(kept)} unfiltered run files written by an earlier job. "
            "--no-keep-unfiltered needs an --outdir of its own (it then holds only manifests), so "
            "those files and their manifest rows stay consistent.")
    dropped = sorted(set(previous) - set(records))
    if dropped:
        log.warning("%d runs in the existing manifest are no longer selected; they are dropped "
                    "from the manifest but their files are left untouched", len(dropped))
    for rid, rec in records.items():  # carry over earlier outcomes, not plan fields
        if rid in previous:
            rec.update({k: v for k, v in previous[rid].items()
                        if (k in RESULT_COLUMNS or k in HP_RESULT_COLUMNS
                            or (k in HP_PLAN_COLUMNS and k not in rec)
                            or k == "_hp_columns") and v != ""})

    months = scope_months(year, args.months)
    days = scope_days(year, args.days)
    in_scope = [rid for rid, rec in records.items()
                if (months is None or rec["month"] in months) and (days is None or rec["day"] in days)]
    if args.max_runs is not None:
        in_scope = in_scope[:args.max_runs]
    actions = {rid: plan_action(records[rid], previous.get(rid), fingerprint, args.overwrite,
                                keep_unfiltered) for rid in in_scope}
    hp_actions = ({rid: plan_hp_action(records[rid], previous.get(rid), hp_fingerprint,
                                       actions[rid], args.overwrite) for rid in in_scope}
                  if hp else {})
    log.info("Resources: %s; downloads %d months at once, up to %d ahead",
             resources.describe(), max(download_workers, 1), prefetch)
    if hp:
        log.info("High-pass: %s; filtered runs under %s", hp.describe(), hp_outdir)

    if args.dry_run:
        on_disk = {month: len(month_files(raw_dir, site, domain, month))
                   for month in {records[rid]["month"] for rid in in_scope}}
        report_dry_run(records, in_scope, actions, on_disk, outdir, args.plan_csv, keep_unfiltered)
        if hp:
            report_hp_dry_run(records, in_scope, hp_actions, sections, selection.timezone)
        return 0
    if args.download_only:
        extra = {day: path for local_day in {records[r].get("hp_local_day") for r in in_scope}
                 if local_day in sections for day, path in sections[local_day]["files"]}
        return download_only(records, in_scope, site, domain, raw_dir, download_workers, extra)

    hp_year_dir = (hp_outdir if flat else hp_outdir / site / str(year)) if hp else None
    hp_lock = (YearLock(hp_year_dir / (f".neon_runs_{site}_{year}.lock" if flat else ".neon_runs.lock"))
               if hp else nullcontext())
    with YearLock(year_dir / ".neon_runs.lock"), hp_lock:
        remove_stale_temporaries(year_dir)
        settings_path = write_settings(year_dir, {
            "settings_hash": fingerprint, "site": site, "domain": domain, "year": year,
            "selection": asdict(selection), "selection_description": selection.describe(),
            "extraction": asdict(settings), "columns": settings.columns(), "units": units(),
            "time_convention": "UTC; run = [timeBgn, timeBgn + 30 min), 36000 samples at 20 Hz",
            "raw_dir": str(raw_dir),
            "footprint_csv": str(args.flux_csv or args.flux_dir / f"{site}_{year}-stat.csv"),
            "versions": {"python": sys.version.split()[0], "pandas": pd.__version__,
                         "numpy": np.__version__, "h5py": h5py.__version__},
            "command": sys.argv, "written_at_utc": datetime.now(timezone.utc).strftime(ISO_UTC),
        })
        log.info("Settings %s written to %s", fingerprint, settings_path)
        if hp:
            if flat:  # other years share the folder: only this site/year's temporaries
                remove_stale_temporaries(hp_year_dir, f".{site}_{year}*.tmp-*", recursive=False)
            else:
                remove_stale_temporaries(hp_year_dir)
            info = json.dumps({
                "hp_settings_hash": hp_fingerprint, "base_settings_hash": fingerprint,
                "site": site, "year": year, "high_pass": hp.content(),
                "function_module": getattr(hp.function, "__module__", ""),
                "unfiltered_outdir": str(outdir) if keep_unfiltered else "(not kept)",
                "filtered_outdir": str(hp_outdir),
                "filtered_layout": "flat" if flat else "SITE/YEAR/MM",
                "selection_description": selection.describe(),
                "procedure": ("per local day: section = [first selected run start - buffer, last "
                              "selected run end + buffer) in UTC on the 20 Hz grid; gap-filled "
                              "working copy; filter once per column; runs cut at original timestamps"),
                "manifest": str(manifest_path),
                "written_at_utc": datetime.now(timezone.utc).strftime(ISO_UTC),
            }, indent=2, default=str)
            # a flat folder holds only filtered runs; the settings stay with the manifest
            for directory in (year_dir,) if flat else (year_dir, hp_year_dir):
                directory.mkdir(parents=True, exist_ok=True)
                write_text_atomic(directory / f"highpass_settings_{hp_fingerprint}.json", info)
            log.info("High-pass settings %s written to %s", hp_fingerprint,
                     year_dir if flat else f"{year_dir} and {hp_year_dir}")

        for rid, action in actions.items():
            if action == "reuse":
                records[rid]["action"] = "reused"
            elif action == "conflict":  # settings_hash keeps describing the file on disk
                records[rid].update(status="conflict", action="none", reason=(
                    f"existing output was made with settings {records[rid].get('settings_hash')}, "
                    f"current settings are {fingerprint}; re-run with --overwrite or another --outdir"))
        for rid, action in hp_actions.items():
            if action == "reuse":
                records[rid]["hp_action"] = "reused"
            elif action == "conflict":  # hp_settings_hash keeps describing the file on disk
                records[rid].update(hp_status="conflict", hp_action="none", hp_reason=(
                    f"existing filtered output was made with settings "
                    f"{records[rid].get('hp_settings_hash')}, current settings are {hp_fingerprint}; "
                    "re-run with --overwrite or another --high-pass-outdir"))
            elif action == "blocked":  # previous filtered outcome left as it is
                records[rid]["hp_action"] = "none"
        todo = [rid for rid in in_scope
                if actions[rid] == "extract" or hp_actions.get(rid) == "extract"]
        replacing = sum(Path(records[rid]["output_path"]).exists() for rid in todo
                        if actions[rid] == "extract" and keep_unfiltered)
        if replacing:
            log.warning("Re-extracting %d runs whose output file exists but is not recorded as "
                        "complete with these settings (interrupted job or --overwrite)", replacing)
        log.info("%d runs in scope: %d to extract, %d reused, %d conflicts",
                 len(in_scope), sum(a == "extract" for a in actions.values()),
                 sum(a == "reuse" for a in actions.values()),
                 sum(a == "conflict" for a in actions.values()))
        if hp:
            counts = pd.Series(list(hp_actions.values())).value_counts()
            log.info("High-pass: %d to filter, %d reused, %d conflicts, %d blocked by unfiltered "
                     "conflicts", counts.get("extract", 0), counts.get("reuse", 0),
                     counts.get("conflict", 0), counts.get("blocked", 0))
        write_manifest(manifest_path, records)

        hp_plan = HighPassPlan(hp, hp_fingerprint, sections, actions, hp_actions) if hp else None
        process_months(todo, records, settings, fingerprint, site, domain, raw_dir,
                       resources, download_workers, prefetch, manifest_path, args, hp_plan)

    statuses = pd.Series([records[rid]["status"] for rid in in_scope]).value_counts()
    log.info("Done. Status of %d runs in scope: %s", len(in_scope),
             ", ".join(f"{k}={v}" for k, v in statuses.items()) or "none")
    bad = sum(int(statuses.get(s, 0)) for s in ("failed", "missing_file", "conflict", "pending"))
    if hp:
        hp_statuses = pd.Series([records[rid].get("hp_status") for rid in in_scope]).value_counts()
        log.info("High-pass status of %d runs in scope: %s", len(in_scope),
                 ", ".join(f"{k}={v}" for k, v in hp_statuses.items()) or "none")
        bad += sum(int(hp_statuses.get(s, 0)) for s in HP_BAD)
    log.info("Manifest: %s", manifest_path)
    return 2 if bad else 0


def process_months(todo, records, settings, fingerprint, site, domain, raw_dir,
                   resources: Resources, download_workers: int, prefetch: int,
                   manifest_path, args, hp_plan: HighPassPlan | None = None) -> None:
    sections = hp_plan.sections if hp_plan else {}
    by_month: dict[str, list[str]] = {}
    for rid in todo:  # with filtering, a local day's runs stay in one month's batch
        month = sections[records[rid]["hp_local_day"]]["month"] if hp_plan else records[rid]["month"]
        by_month.setdefault(month, []).append(rid)
    months = sorted(by_month)

    def section_files(month: str) -> dict[str, str]:
        """Daily files (day -> path) of the sections of `month`'s runs."""
        return {day: path for local_day in {records[r]["hp_local_day"] for r in by_month[month]}
                for day, path in sections[local_day]["files"]} if hp_plan else {}

    def months_to_download(month: str) -> list[str]:
        """Months of missing run files, plus months of missing buffer-only files
        that this job processes anyway (others are not downloaded)."""
        files = section_files(month) | {records[r]["day"]: records[r]["raw_file"] for r in by_month[month]}
        run_days = {records[r]["day"] for r in by_month[month]}
        return sorted({day[:7] for day, path in files.items()
                       if not Path(path).is_file() and (day in run_days or day[:7] in by_month)})

    needs = {m: [] if args.no_download else months_to_download(m) for m in months}
    need_download = sorted({m for ms in needs.values() for m in ms})
    downloader = Downloader(site, domain, raw_dir, download_workers)
    extractor = Extractor(resources.workers, resources.worker_gb * GIB)
    done_runs, total_runs = 0, len(todo)
    rss_warned = False
    try:
        for i, month in enumerate(months):
            t_month = time.perf_counter()
            # Download this month and up to `prefetch` later ones (pool runs
            # `download_workers` of them at a time).
            for m in [m for m in need_download if m >= month][:prefetch + 1]:
                downloader.start(m)
            dl_error = "; ".join(e for m in needs[month] if (e := downloader.finish(m))) or None

            tasks: list[DayTask | SectionTask] = []
            day_runs: dict[str, list[str]] = {}
            if hp_plan:  # one task per local day's section instead of per daily file
                tasks = section_tasks(by_month[month], records, settings, fingerprint,
                                      hp_plan, args, dl_error)
            else:
                for rid in by_month[month]:
                    day_runs.setdefault(records[rid]["day"], []).append(rid)
            for day, rids in sorted(day_runs.items()):
                raw_file = records[rids[0]]["raw_file"]
                if not Path(raw_file).is_file():
                    why = ("not on disk and --no-download is set" if args.no_download else
                           f"not available after download ({dl_error or 'server may not have this day'}); "
                           "re-run to retry")
                    for rid in rids:
                        record_outcome(records[rid], {"status": "missing_file", "action": "none",
                                                      "reason": f"daily file {why}"}, fingerprint)
                    continue
                runs = tuple(RunTask(rid, pd.Timestamp(records[rid]["start_utc"]),
                                     pd.Timestamp(records[rid]["end_utc_exclusive"]),
                                     records[rid]["output_path"]) for rid in rids)
                tasks.append(DayTask(day, raw_file, runs, settings))

            if hp_plan:
                log.info("[%s] %d runs on %d local-day sections", month, len(by_month[month]), len(tasks))
            else:
                log.info("[%s] %d runs on %d daily files (%d files missing)", month,
                         len(by_month[month]), len(tasks), len(day_runs) - len(tasks))

            def apply(task: DayTask | SectionTask, results: list[dict]) -> None:
                nonlocal done_runs, rss_warned
                hp_summary: dict[str, int] = {}
                for row in results:
                    hp_part = {k: row.pop(k) for k in list(row) if k in HP_ROW_KEYS}
                    if "status" in row:  # absent when the unfiltered output is reused
                        record_outcome(records[row["run_id"]], row, fingerprint)
                    if hp_part:
                        record_hp_outcome(records[row["run_id"]], hp_part, hp_plan.fingerprint)
                        hp_summary[hp_part["hp_status"]] = hp_summary.get(hp_part["hp_status"], 0) + 1
                done_runs += len(results)
                write_manifest(manifest_path, records)
                summary = pd.Series([r.get("status", "reused") for r in results]).value_counts().to_dict()
                if hp_summary:
                    summary = {**summary, "high-pass": hp_summary}
                first = results[0] if results else {}
                peak = first.get("worker_maxrss_mb")
                log.info("[%s] %s: %s (%.1fs, worker peak %s MB) - %d/%d runs", month, task.day,
                         summary, first.get("task_seconds", 0), peak or "?", done_runs, total_runs)
                if peak and not rss_warned and peak > 1.25 * resources.worker_gb * 1024:
                    log.warning("Worker peak %d MB exceeds the %.0f MB estimate; pass "
                                "--worker-memory-gb %.1f so workers are sized correctly",
                                peak, resources.worker_gb * 1024, peak / 1024 * 1.2)
                    rss_warned = True

            extractor.run(tasks, apply)

            if args.cleanup_raw:
                later = {path for m in months[i + 1:] for path in section_files(m).values()}
                cleanup_month(month, by_month[month], records, downloader, site, domain, raw_dir,
                              keep=later)
            gc.collect()
            log.info("[%s] month finished in %.0fs (%d/%d months)", month,
                     time.perf_counter() - t_month, i + 1, len(months))
    finally:
        downloader.shutdown()
        extractor.shutdown()
        write_manifest(manifest_path, records)


def section_tasks(rids, records, settings, fingerprint, hp_plan: HighPassPlan, args,
                  dl_error) -> list[SectionTask]:
    """One SectionTask per local day of `rids`; runs whose own daily file is
    missing are recorded here instead."""
    by_day: dict[str, list[str]] = {}
    for rid in rids:
        by_day.setdefault(records[rid]["hp_local_day"], []).append(rid)
    tasks = []
    for local_day, day_rids in sorted(by_day.items()):
        sec = hp_plan.sections[local_day]
        runs, write_raw, hp_outputs = [], set(), {}
        for rid in day_rids:
            rec = records[rid]
            raw_todo = hp_plan.raw_actions[rid] == "extract"
            hp_todo = hp_plan.hp_actions[rid] == "extract"
            if not Path(rec["raw_file"]).is_file():
                why = ("not on disk and --no-download is set" if args.no_download else
                       f"not available after download ({dl_error or 'server may not have this day'}); "
                       "re-run to retry")
                if raw_todo:
                    record_outcome(rec, {"status": "missing_file", "action": "none",
                                         "reason": f"daily file {why}"}, fingerprint)
                if hp_todo:
                    record_hp_outcome(rec, {"hp_status": "skipped_context", "hp_action": "none",
                                            "hp_reason": f"the run's daily file is {why}",
                                            **hp_plan.settings.manifest_fields()}, hp_plan.fingerprint)
                continue
            runs.append(RunTask(rid, pd.Timestamp(rec["start_utc"]),
                                pd.Timestamp(rec["end_utc_exclusive"]), rec["output_path"]))
            if raw_todo:
                write_raw.add(rid)
            if hp_todo:
                hp_outputs[rid] = rec["hp_output_path"]
        if runs:
            files = tuple(SectionFile(day, path, Path(path).is_file()) for day, path in sec["files"])
            tasks.append(SectionTask(local_day, sec["start"], sec["end"], files, tuple(runs),
                                     frozenset(write_raw), hp_outputs, settings, hp_plan.settings,
                                     args.keep_unfiltered))
    return tasks


HP_ROW_KEYS = frozenset(HP_RESULT_COLUMNS) | {"_hp_columns"}


def record_outcome(record: dict, result: dict, fingerprint: str) -> None:
    for col in RESULT_COLUMNS:
        record.pop(col, None)
    record.update(result, settings_hash=fingerprint)


def record_hp_outcome(record: dict, result: dict, hp_fingerprint: str) -> None:
    for col in HP_ROW_KEYS:
        record.pop(col, None)
    record.update(result, hp_settings_hash=hp_fingerprint)


def cleanup_month(month, rids, records, downloader, site, domain, raw_dir,
                  keep: set[str] = frozenset()) -> None:
    """Delete raw files this invocation downloaded for `month`, if all its runs
    succeeded; files in `keep` (needed by later high-pass sections) stay."""
    if month not in downloader.preexisting:
        return
    bad = [r for r in rids if records[r]["status"] in ("failed", "missing_file")
           or records[r].get("hp_status") == "failed"]
    if bad:
        log.warning("[%s] Keeping downloaded raw files: %d runs failed or missing", month, len(bad))
        return
    new = {p for p in month_files(raw_dir, site, domain, month) - downloader.preexisting[month]
           if str(p) not in keep}
    for path in sorted(new):
        path.unlink()
    log.info("[%s] Removed %d raw files downloaded by this run", month, len(new))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export 20 Hz NEON turbulence data for selected 30-min runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("year", type=int)
    p.add_argument("--site", default=DEFAULT_SITE)
    p.add_argument("--domain", help="NEON domain, e.g. D10 (inferred if omitted)")

    g = p.add_argument_group("paths")
    g.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="daily ECTE .h5 files")
    g.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    g.add_argument("--flux-dir", type=Path, default=DEFAULT_FLUX_DIR, help="holds {SITE}_{YEAR}-stat.csv")
    g.add_argument("--flux-csv", type=Path, help="explicit footprint CSV (overrides --flux-dir)")
    g.add_argument("--flux-savepath", type=Path, default=DEFAULT_FLUX_SAVEPATH,
                   help="raw DP4 downloads used by neon_flux.process_year")

    g = p.add_argument_group("run selection")
    g.add_argument("--criteria", nargs="+", default=list(SelectionConfig.criteria),
                   choices=sorted(CRITERIA))
    g.add_argument("--zeta-max", type=float, default=SelectionConfig.zeta_max,
                   help="near_neutral: |paraStbl| < ZETA_MAX")
    g.add_argument("--timezone",
                   help="local timezone of the site (IANA name, e.g. Etc/GMT+7 = UTC-7 all year); "
                        f"required unless the site is in SITE_TIMEZONES {SITE_TIMEZONES}")
    g.add_argument("--hour-start", default=LOCAL_HOUR_START,
                   help="time_of_day: earliest local run start (HH:MM)")
    g.add_argument("--hour-end", default=LOCAL_HOUR_END,
                   help="time_of_day: local run start must be before this (HH:MM; 24:00 = midnight)")

    g = p.add_argument_group("extraction")
    g.add_argument("--position", help="tower position, e.g. 000_040 (inferred if only one)")
    g.add_argument("--densities", action=argparse.BooleanOptionalAction, default=True,
                   help="include IRGA molar densities")
    g.add_argument("--mask-flagged", action=argparse.BooleanOptionalAction, default=True,
                   help="set samples with a failed quality flag to NaN (as in the notebook)")
    g.add_argument("--mask-not-evaluated", action=argparse.BooleanOptionalAction, default=True,
                   help="also mask flag value -1 (as in the notebook)")
    g.add_argument("--min-valid-fraction", type=float, default=1.0,
                   help="fraction of samples valid in all variables for a run to count as complete")
    g.add_argument("--incomplete", choices=("export", "skip"), default="export",
                   help="what to do with runs below --min-valid-fraction (gaps are never filled)")
    g.add_argument("--format", choices=("csv", "parquet"), default="csv")
    g.add_argument("--max-block-minutes", type=int, default=180,
                   help="longest span read from a daily file at once (bounds worker memory)")
    g.add_argument("--overwrite", action="store_true",
                   help="replace outputs that were made with different settings")

    g = p.add_argument_group("high-pass filtering (optional; defaults set at the top of neon_runs.py)")
    g.add_argument("--high-pass", action=argparse.BooleanOptionalAction, default=ENABLE_HIGH_PASS_FILTER,
                   help="also write high-pass filtered runs (unfiltered runs are written as usual)")
    g.add_argument("--high-pass-cutoff-hz", type=float, default=HIGH_PASS_CUTOFF_HZ,
                   help="frequencies strictly below this are removed")
    g.add_argument("--high-pass-buffer-minutes", type=int, default=HIGH_PASS_BUFFER_MINUTES,
                   help="context read on each side of a local day's selected runs")
    g.add_argument("--high-pass-outdir", type=Path, default=HIGH_PASS_OUTPUT_DIR,
                   help="filtered runs, same layout and file names as --outdir")
    g.add_argument("--high-pass-flat", action=argparse.BooleanOptionalAction, default=HIGH_PASS_FLAT,
                   help="filtered runs directly in --high-pass-outdir, no SITE/YEAR/MM folders")
    g.add_argument("--keep-unfiltered", action=argparse.BooleanOptionalAction, default=KEEP_UNFILTERED,
                   help="write the unfiltered runs; --no-keep-unfiltered keeps only the filtered "
                        "runs (needs --high-pass and an --outdir without unfiltered runs)")
    g.add_argument("--high-pass-columns", nargs="+", default=HIGH_PASS_COLUMNS,
                   help="columns to filter (default: all eligible measurement columns)")
    g.add_argument("--gap-fill-method", choices=("interpolate", "mean"), default=GAP_FILL_METHOD)
    g.add_argument("--gap-fill-interpolation-method", default=GAP_FILL_INTERPOLATION_METHOD,
                   help="pandas interpolation method for --gap-fill-method interpolate")
    g.add_argument("--gap-fill-max-gap-seconds", type=float, default=GAP_FILL_MAX_GAP_SECONDS,
                   help="longest gap filled before filtering; longer gaps skip the filtered runs")
    g.add_argument("--gap-fill-max-missing-fraction", type=float,
                   default=GAP_FILL_MAX_MISSING_FRACTION,
                   help="per column, in each run and in its whole section")

    g = p.add_argument_group("scope")
    g.add_argument("--months", nargs="+", help="only these months, e.g. 2 3, 2024-02, or 3-6")
    g.add_argument("--days", nargs="+", help="only runs starting on these UTC dates (YYYY-MM-DD)")
    g.add_argument("--max-runs", type=int, help="only the first N runs in scope")
    g.add_argument("--dry-run", action="store_true",
                   help="report selection, files, and outputs; download no 20 Hz data")
    g.add_argument("--plan-csv", type=Path, help="with --dry-run, write the full plan here")
    g.add_argument("--download-only", action="store_true",
                   help="download the needed months (concurrently) and stop; e.g. on a node with "
                        "internet access before an extraction job run with --no-download")

    g = p.add_argument_group("execution")
    g.add_argument("--workers", type=int, default=2, help="extraction processes")
    g.add_argument("--download-workers", type=int, default=2,
                   help="months downloaded concurrently (one neon_month.sh each)")
    g.add_argument("--prefetch-months", type=int,
                   help="how many months may be downloaded ahead of extraction (bounds disk use); "
                        "default: --download-workers")
    g.add_argument("--serial", action="store_true", help="no worker processes or threads")
    g.add_argument("--max-memory-gb", type=float,
                   help="memory budget for this job; default: memory free at start, "
                        "capped by cgroup limits (e.g. the scheduler's --mem)")
    g.add_argument("--worker-memory-gb", type=float,
                   help="override the per-worker peak memory estimate")
    g.add_argument("--no-download", action="store_true", help="never download 20 Hz data")
    g.add_argument("--no-flux-download", action="store_true",
                   help="fail instead of creating a missing footprint CSV")
    g.add_argument("--flux-cleanup", action="store_true",
                   help="let neon_flux delete its DP4 downloads after writing the CSV")
    g.add_argument("--cleanup-raw", action="store_true",
                   help="delete daily files downloaded by this run once their month succeeds")
    g.add_argument("-v", "--verbose", action="store_true")

    args = p.parse_args(argv)
    if not 0 <= args.min_valid_fraction <= 1:
        p.error("--min-valid-fraction must be between 0 and 1")
    if args.high_pass_buffer_minutes < 0 or args.gap_fill_max_gap_seconds < 0 \
            or not 0 <= args.gap_fill_max_missing_fraction <= 1:
        p.error("--high-pass-buffer-minutes and --gap-fill-max-gap-seconds must be >= 0, "
                "--gap-fill-max-missing-fraction between 0 and 1")
    if args.workers < 1 or args.download_workers < 0 or (args.prefetch_months or 0) < 0:
        p.error("--workers must be >= 1, --download-workers and --prefetch-months >= 0 "
                "(use --serial for no pools)")
    if not args.keep_unfiltered and not args.high_pass:
        p.error("--no-keep-unfiltered needs --high-pass (otherwise nothing would be written)")
    if args.download_only and (args.no_download or args.dry_run):
        p.error("--download-only cannot be combined with --no-download or --dry-run")
    for flag in ("hour_start", "hour_end"):
        try:
            _parse_hhmm(getattr(args, flag))
        except ValueError:
            p.error(f"--{flag.replace('_', '-')} must be HH:MM")
    if args.format == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            p.error("--format parquet needs pyarrow")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    # Workers use pandas/numpy single-threaded; keep libraries from oversubscribing.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    def on_term(signum, _frame):
        for sig in (signal.SIGTERM, signal.SIGHUP):  # a repeat (e.g. also forwarded by
            signal.signal(sig, signal.SIG_IGN)       # neon_years.py) must not cut the saving short
        log.error("Received signal %d; saving the manifest. Re-run the same command to resume", signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)   # scheduler time limit, kill
    signal.signal(signal.SIGHUP, on_term)    # terminal or interactive session closed
    try:
        return run(args)
    except KeyboardInterrupt:
        log.error("Interrupted; re-run the same command to resume")
        return 130
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        log.error("%s: %s", type(exc).__name__, exc, exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
