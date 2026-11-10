"""
preprocessing.py
----------------
Signal-conditioning routines for high-frequency micrometeorological records.

All functions are *pure* (they operate on copies of their inputs) to make
pipelines explicit and avoid accidental mutation.

Functions
---------
reindex_to_uniform_grid   : Fill temporal gaps with NaN rows.
despike                   : Remove spikes via rolling statistics or global threshold.
density_corrections       : WPL correction for CO₂ and H₂O mixing ratios.
rotate_to_mean_flow       : Double rotation to align streamwise axis with mean wind.
high_pass_filter          : FFT-based high-pass filter.
"""

from __future__ import annotations

import warnings
from typing import Union
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq, ifft


# ---------------------------------------------------------------------------
# Temporal grid utilities
# ---------------------------------------------------------------------------

def reindex_to_uniform_grid(df: pd.DataFrame, fsamp: str) -> pd.DataFrame:
    """
    Reindex *df* to a uniform datetime grid, inserting NaN rows for missing
    timestamps.

    Parameters
    ----------
    df : pd.DataFrame
        Must carry a ``DatetimeIndex``.
    fsamp : str
        Pandas offset alias for the sampling interval, e.g. ``"100ms"``.

    Returns
    -------
    pd.DataFrame
        Reindexed copy; missing rows are filled with NaN.

    Raises
    ------
    ValueError
        If the index is not a ``DatetimeIndex``.
    """
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        raise ValueError("DataFrame index must be a DatetimeIndex.")

    df = df.copy()
    full_index = pd.date_range(start=df.index[0], end=df.index[-1], freq=fsamp)
    df = df.reindex(full_index)

    n_missing = len(df) - len(df)  # already reindexed; gap count computed below
    n_missing = full_index.size - (full_index.size - df.isna().all(axis=1).sum())
    if df.isna().all(axis=1).sum() > 0:
        warnings.warn(
            f"{df.isna().all(axis=1).sum()} missing timestamps filled with NaN.",
            stacklevel=2,
        )
    return df


# ---------------------------------------------------------------------------
# Despiking
# ---------------------------------------------------------------------------


def despike(
    df: pd.DataFrame,
    cols: Union[str, list[str]],
    window: int | None = None,
    threshold: float = 3.0,
    method: str = "rolling",
    interp_method: str = "linear",
) -> pd.DataFrame:
    """
    Flag and linearly interpolate over spikes in one or more columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input time series.
    cols : str or list of str
        Column(s) to process.
    window : int or None
        Rolling window length.  Defaults to 10 % of the record length (min 5).
    threshold : float
        Number of standard deviations (or MAD units) defining a spike.
    method : {"rolling", "global", "median_absolute_deviation"}
        Detection method.  ``"median_absolute_deviation"`` is most robust for
        heavy-tailed and skewed distributions.
    interp_method : str
        Pandas interpolation method used to fill spike positions.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with spikes replaced by interpolated values; pre-existing
        NaN positions are preserved.
    """
    df = df.copy()
    if isinstance(cols, str):
        cols = [cols]
    if window is None and method != "global":
        window = max(int(len(df) * 0.1), 5)

    for col in cols:
        original_nans = df[col].isna()
        df.loc[original_nans, col] = df[col].mean()  # temp fill to avoid stat bias

        if method == "global":
            spikes = np.abs(df[col] - df[col].mean()) > threshold * df[col].std()

        elif method == "rolling":
            rm = (
                df[col]
                .rolling(window=window, center=True)
                .mean()
                .fillna(df[col].mean())
            )
            rs = df[col].rolling(window=window, center=True).std().fillna(df[col].std())
            spikes = np.abs(df[col] - rm) > threshold * rs

        elif method == "median_absolute_deviation":
            rmed = df[col].rolling(window=window, center=True).median()
            dev_col = f"_dev_{col}"
            df[dev_col] = np.abs(df[col] - rmed)
            rmad = df[dev_col].rolling(window=window, center=True).median()
            rmed = rmed.fillna(df[col].median())
            rmad = rmad.fillna(df[dev_col].median())
            spikes = np.abs(df[col] - rmed) > threshold * rmad
            df.drop(columns=[dev_col], inplace=True)

        else:
            raise ValueError(f"Unknown despiking method: {method!r}")

        df.loc[spikes, col] = np.nan
        df[col] = df[col].interpolate(method=interp_method, limit_direction="both")
        df.loc[original_nans, col] = np.nan  # restore original gaps

    return df


# ---------------------------------------------------------------------------
# Atmospheric corrections
# ---------------------------------------------------------------------------


def density_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """
    WPL air-density correction for CO₂ and H₂O mixing ratios.

    Adjusts concentrations to account for density fluctuations caused by
    temperature and pressure variations (ideal gas law). The corrected concentrations represent values
    normalized to the mean air density over the sample period.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ``"CO2"`` [µmol/mol], ``"Q"`` [mmol/mol],
        ``"T"`` [°C], ``"P"`` [kPa].

    Returns
    -------
    pd.DataFrame
        Copy with added columns ``"CO2_corr"`` and ``"Q_corr"``, and
        ``"rho"`` [kg m⁻³].  Intermediate ``T_K`` and ``P_Pa`` columns are
        dropped.
    """
    R = 8.3143  # J mol⁻¹ K⁻¹ - universal gas constant
    M_air = 29.0  # g mol⁻¹ - molecular weight of air
    Rd = 1000.0 * R / M_air  # J kg⁻¹ K⁻¹ - gas constant for air

    df = df.copy()
    df["T_K"] = df["T"] + 273.15
    df["P_Pa"] = df["P"] * 1e3
    df["rho"] = df["P_Pa"] / (Rd * df["T_K"])  # kg/m3 - instantaneous density of air
    mean_rho = df["rho"].mean()

    df["CO2_corr"] = (mean_rho / df["rho"]) * df["CO2"]  # adjusted CO2 concentration
    df["Q_corr"] = (mean_rho / df["rho"]) * df[
        "Q"
    ]  # adjusted water vapor concentration

    return df.drop(columns=["T_K", "P_Pa"])


def rotate_to_mean_flow(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rotate horizontal wind components so that the mean cross-wind is zero.

    Sets ``ur`` (streamwise) and ``vr`` (cross-stream) from ``u`` and ``v``
    via a single yaw rotation by angle θ = arctan2(⟨v⟩, ⟨u⟩).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ``"u"`` and ``"v"`` [m s⁻¹].

    Returns
    -------
    pd.DataFrame
        Copy with added columns ``"ur"`` and ``"vr"``.
    """
    df = df.copy()
    theta = np.arctan2(df["v"].mean(), df["u"].mean())
    df["ur"] = np.cos(theta) * df["u"] + np.sin(theta) * df["v"]
    df["vr"] = -np.sin(theta) * df["u"] + np.cos(theta) * df["v"]
    return df

# ---------------------------------------------------------------------------
# HPF NEON Dataset utilites
# ---------------------------------------------------------------------------

def calculate_specific_humidity(h2o_dry_mmol_mol):
    epsilon = 0.62198
    chi_d = h2o_dry_mmol_mol * 1e-3

    r = epsilon * chi_d
    q_kg_kg = r / (1.0 + r)
    return 1000.0 * q_kg_kg # g/kg

def load_neon_run(run_id: str, dir: str | Path) -> pd.DataFrame:
    """Load one 20 Hz run written by neon_runs.py.

    run_id   : e.g. "CPER_20240212T180000Z" (the manifest's run_id column)
    year_dir : the "runs20hz/{SITE}/{YEAR}" folder
    Returns a DataFrame indexed by UTC sample time ("time", tz-aware).
    """
    dir = Path(dir)
    cols_rename = {'u_m_s':'u', 'v_m_s':'v', 'w_m_s':'w', 'sonic_temperature_K':'T'}

    for ext in ("parquet", "csv"):              # two stat() calls, no file is opened
        path = dir / f"{run_id}_20hz.{ext}"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"no .parquet or .csv output for {run_id} in {dir}")

    if ext == "parquet":
        df = pd.read_parquet(path)            # index and dtypes stored in the file
        
    else:
        df = pd.read_csv(path, index_col="time", float_precision="round_trip")
        df.index = pd.to_datetime(df.index, format="%Y-%m-%dT%H:%M:%S.%fZ", utc=True)
    df = df.rename(columns=cols_rename)
    df["q"] = calculate_specific_humidity(df['h2o_dry_mmol_mol'])
    
    if df.attrs: # if high-pass filtered
        df.attrs["raw_mean"] = {cols_rename.get(k, k): v for k, v in df.attrs["raw_mean"].items()}
        df.attrs["raw_mean"]["q"] = calculate_specific_humidity(df.attrs["raw_mean"]["h2o_dry_mmol_mol"])
        df.attrs["raw_mean"] = {
            k: v
            for k, v in df.attrs["raw_mean"].items()
            if k in [*cols_rename.values(), "q"]
        }
    return df[[*cols_rename.values(), "q"]]


def rotate_to_mean_flow_hpf(
    df: pd.DataFrame,
    *,
    u_key: str = "u",
    v_key: str = "v",
) -> pd.DataFrame:
    """
    Rotate horizontal wind using unfiltered run means in df.attrs.

    Adds:
        ur: streamwise velocity
        vr: cross-stream velocity

    The supplied means must describe the same analysis run.
    """
    try:
        mean_u = float(df.attrs["raw_mean"][u_key])
        mean_v = float(df.attrs["raw_mean"][v_key])
    except KeyError as exc:
        raise KeyError(
            f"Missing raw wind mean in metadata: {exc.args[0]!r}"
        ) from exc

    if not np.isfinite([mean_u, mean_v]).all():
        raise ValueError("Raw wind means must be finite.")

    if np.hypot(mean_u, mean_v) == 0:
        raise ValueError("Mean wind direction is undefined.")

    theta = np.arctan2(mean_v, mean_u)
    c, s = np.cos(theta), np.sin(theta)

    out = df.copy()
    out["ur"] = c * df[u_key] + s * df[v_key]
    out["vr"] = -s * df[u_key] + c * df[v_key]
    return out


# ---------------------------------------------------------------------------
# Spectral filtering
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
        Input time series.
    dt : float
        Sampling interval [s].
    cutoff_freq : float
        Cutoff frequency [Hz].  Frequencies below this are zeroed.

    Returns
    -------
    ndarray
        Filtered signal (real part of inverse FFT).
    """
    N = len(signal)
    freq = fftfreq(N, d=dt)
    fft_vals = fft(signal)
    fft_vals[np.abs(freq) < cutoff_freq] = 0.0
    return ifft(fft_vals).real


def apply_high_pass(
    df: pd.DataFrame,
    *,
    cols: list[str],
    dt: float,
    cutoff_freq: float,
    keep: list[str] | None = None,
) -> pd.DataFrame:
    """
    Apply a high-pass filter to selected columns.

    Parameters
    ----------
    df : DataFrame
        Input run.
    cols : list[str]
        Columns to filter.
    dt : float
        Sampling interval.
    cutoff_freq : float
        Cutoff frequency for mesoscale removal.
    keep : list[str] | None, default=None
        Columns to keep in the returned DataFrame as raw data.

    Returns
    -------
    DataFrame
        Filtered copy of input.
    """
    df = df.copy()

    if keep is not None:
        for col in keep:
            df[col + "_raw"] = df[col].to_numpy()

    for col in cols:
        df[col] = high_pass_filter(
            df[col].to_numpy(),
            dt=dt,
            cutoff_freq=cutoff_freq,
        )
    return df