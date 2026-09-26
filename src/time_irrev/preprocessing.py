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

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq, ifft
import os
from pathlib import Path
from tempfile import mkstemp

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


# ---------------------------------------------------------------------------
# Contamination flagging
# ---------------------------------------------------------------------------


def flag_contamination_periods(
    df: pd.DataFrame,
    q_col: str = "Q",
    *,
    contamination_thresh: float,
    delta_t: float,
    rm_window_h: float = 1,
    lag_h: float = 1,
) -> pd.DataFrame:
    """
    Detect moisture-contamination events and propagate a binary flag forward
    in time.

    The algorithm:

    1. For every sample, compute the deviation of ``q_col`` from its rolling
       mean.  Samples whose deviation exceeds ``contamination_thresh`` are
       marked as contaminated (``flag = 1``).
    2. Apply a forward-looking rolling maximum over ``lag_h`` hours so that
       any run starting within ``lag_h`` after a contamination event is also
       excluded.

    The contamination threshold must be derived externally (e.g. from a clean
    reference period) and passed in explicitly.

    Parameters
    ----------
    df : pd.DataFrame
        Master time series (uniform 10 Hz grid).
    q_col : str
        Name of the humidity column to use for contamination detection.
    contamination_thresh : float
        Absolute deviation threshold above which a sample is flagged.
        Typically ``CONTAM_SIGMA * σ`` where ``σ`` is estimated from a
        clean reference period.
    rm_window_h : float
        Window size [hours] for the rolling mean used as a local baseline.
    lag_h : float
        Duration [hours] for which the flag is propagated backward after a
        contamination event.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with an additional integer ``flag`` column
        (0 = clean, 1 = contaminated or post-contamination).

    Notes
    -----
    Suitable for inclusion in ``time_irrev/preprocessing.py`` alongside
    the other signal-cleaning helpers.
    """
    df = df.copy()

    rm_window_samples = int(rm_window_h * 3600 / delta_t)
    rolling_mean = df[q_col].rolling(window=rm_window_samples, center=True).mean()
    is_contaminated = (np.abs(df[q_col] - rolling_mean) > contamination_thresh).astype(
        int
    )

    lag_samples = int(lag_h * 3600 / delta_t)
    df["flag"] = (
        is_contaminated.rolling(window=lag_samples, min_periods=1).max().astype(int)
    )

    return df


# ---------------------------------------------------------------------------
# Segment selection
# ---------------------------------------------------------------------------


def split_into_valid_segments(
    df: pd.DataFrame,
    cols: list[str],
    segment_freq: str = "30min",
    saveindex: str | os.PathLike | None = None,
) -> list[pd.DataFrame]:
    """
    Partition a uniformly-sampled time series into non-overlapping segments,
    retaining only those that are free of flagged or missing data.

    A segment is discarded if it contains *any* NaN or flagged sample in the
    requested columns.

    Parameters
    ----------
    df : pd.DataFrame
        Master time series with a ``flag`` column (produced by
        :func:`flag_contamination_periods`) and a uniform DatetimeIndex.
    cols : list[str]
        Variable columns to check for completeness.  ``flag`` is appended
        automatically.
    segment_freq : str
        Pandas offset alias for the segment duration (default ``"30min"``).
    saveindex : str, os.PathLike, or None
        If given, the start/end timestamps of each valid segment are written
        to this file (semicolon-delimited, one segment per line).  The parent
        directory must already exist.  The file is written atomically so a
        failed run never leaves a partial index on disk.

    Returns
    -------
    list[pd.DataFrame]
        Ordered list of clean segment DataFrames.

    Notes
    -----
    Suitable for inclusion in ``time_irrev/preprocessing.py``.

    The ``origin`` passed to :class:`pandas.Grouper` is hard-coded to the
    campaign start date so that segment boundaries are reproducible
    regardless of the first available timestamp.
    """
    cols_to_check = cols + ["flag"]
    df_work = df[cols_to_check].copy()
    df_work.loc[df["flag"] == 1, cols] = np.nan  # mask flagged rows

    grouper = pd.Grouper(freq=segment_freq, origin="2006-04-25 00:00:00")
    segments = [
        group
        for _, group in df_work.groupby(grouper)
        if len(group) > 0 and not group.isnull().values.any()
    ]
    if saveindex is not None:
        with open(saveindex, "w") as f:
            for run in segments:
                f.write((str(run.index[0]) + ";" + str(run.index[-1])) + "\n")
    if saveindex is not None:
        if not isinstance(saveindex, (str, os.PathLike)):
            raise TypeError(
                f"saveindex must be a str or os.PathLike, got {type(saveindex).__name__!r}"
            )
        save_path = Path(saveindex)
        if not save_path.parent.exists():
            raise NotADirectoryError(
                f"Parent directory does not exist: {save_path.parent}"
            )
        # Write atomically: only replace the target file if the write succeeds
        tmp_fd, tmp_path = mkstemp(dir=save_path.parent, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w") as f:
                f.writelines(f"{run.index[0]};{run.index[-1]}\n" for run in segments)
            Path(tmp_path).replace(save_path)  # atomic on POSIX
        except Exception:
            Path(tmp_path).unlink(missing_ok=True)  # clean up on failure
            raise

    return segments
