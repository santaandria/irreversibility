"""
turbulence.py
-------------
Micrometeorological calculations: turbulent fluxes, friction velocity,
Monin-Obukhov stability, and quadrant (ejection/sweep) analysis.
Turbulence run processing.

All functions are *dimensionally explicit*: units are stated in docstrings
and variable names follow standard micrometeorological notation.

References
----------
Brutsaert (1982), Evaporation into the Atmosphere.
Katul et al. (2008), Physics of Fluids.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import os
from collections.abc import Callable
from typing import TypeVar, Sequence
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from .statistics import check_stationarity, acf_and_integral_scale
from .preprocessing import apply_high_pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes for structured outputs
# ---------------------------------------------------------------------------


@dataclass
class TurbulentFluxes:
    """Container for eddy-covariance flux results."""

    ustar: float  # friction velocity [m s⁻¹]
    Hs: float  # sensible heat flux [W m⁻²]
    Le: float  # latent heat flux [W m⁻²]
    Fc: float  # CO₂ flux [mol m⁻² s⁻¹]
    L: float  # Monin-Obukhov length [m]
    stab: float  # stability parameter ζ = (z-d)/L [–]


@dataclass
class QuadrantFlux:
    """Container for quadrant-analysis results."""

    delta_so: float  # relative importance of sweeps minus ejections [–]
    d_time: float  # fractional time difference (sweeps - ejections) [–]


# ---------------------------------------------------------------------------
# Eddy-covariance fluxes
# ---------------------------------------------------------------------------


def compute_turbulent_fluxes(
    df: pd.DataFrame,
    *,
    z_eff: float | None = None,
    cp: float | str = 1005.0,
    rho_mean: float | None = None,
    T_raw: str | None = None,
) -> TurbulentFluxes:
    """
    Compute turbulent fluxes from a pre-processed eddy-covariance run.
    Must contain columns for ``ur``, ``vr``, ``w``, ``T``, and optionally ``CO2_corr`` and ``Q_corr``.

    Parameters
    ----------
    df : pd.DataFrame
        Eddy-covariance data.

    z_eff : float, optional
        Effective measurement height above the displacement plane [m].
        If None, Monin-Obukhov stability is not computed.

    cp : float or str, default=1005.
        Specific heat capacity [J kg⁻¹ K⁻¹]. If a string is supplied,
        it is interpreted as the name of a column in `df`.

    rho_mean : float, optional
        Mean air density [kg m⁻³]. Used only if the dataframe does not
        contain a ``rho`` column.

    T_raw : float, optional
        Column name containing the raw temperature data [K]. Used only if the dataframe contains high-pass
        filtered data and the Monin-Obukhov length is to be computed.

    Returns
    -------
    TurbulentFluxes
    """
    df = df.copy()

    T_mean = df["T"].mean() if T_raw is None else df[T_raw].mean()

    # ------------------------------------------------------------------
    # Temperature units
    # Atmospheric temperatures are assumed to be:
    #   T < 150  -> degrees Celsius
    #   T >= 150 -> Kelvin
    # ------------------------------------------------------------------
    if T_mean < 150.0:
        T_mean_C = T_mean
        T_mean_K = T_mean + 273.15
    else:
        T_mean_K = T_mean
        T_mean_C = T_mean - 273.15

    # Latent heat of vaporisation (temperature-dependent regression)
    # Brutsaert (1982) / Henderson-Sellers (1984)
    # Formula expects temperature in °C.
    Lv = (2.5012 - 0.0024 * T_mean_C) * 1e6  # J kg⁻¹

    # Specific heat
    if isinstance(cp, str):
        Cp = df[cp].mean()
    else:
        Cp = cp

    # Mean density
    if "rho" in df:
        rho = df["rho"].mean()
    elif rho_mean is not None:
        rho = rho_mean
    else:
        raise ValueError("No 'rho' column found and no rho_mean was provided.")

    # Variables for which fluctuations will be computed
    vars_ = ["ur", "vr", "w", "T"]

    if "CO2_corr" in df:
        vars_.append("CO2_corr")

    if "Q_corr" in df:
        vars_.append("Q_corr")

    # Turbulent fluctuations (Reynolds decomposition)
    fluc = {}
    for var in vars_:
        fluc[var] = df[var] - df[var].mean()

    cov = pd.DataFrame(fluc).cov()
    ustar = (cov.loc["ur", "w"] ** 2 + cov.loc["vr", "w"] ** 2) ** (1 / 4)  # m s⁻¹
    Hs = rho * Cp * cov.loc["T", "w"]  # W m⁻²

    # Optional fluxes
    Le = np.nan
    if "Q_corr" in cov:
        Le = cov.loc["Q_corr", "w"] * 1e-3 * Lv  # W m⁻² # m/s g/m3 1e-3 kg/g J/kg

    Fc = np.nan
    if "CO2_corr" in cov:
        Fc = cov.loc["CO2_corr", "w"] / 44.009e-3  # mol m⁻² s⁻¹

    # Monin-Obukhov length (positive → stable, negative → unstable)
    eps = np.finfo(float).eps
    wT_flux = cov.loc["T", "w"] / T_mean_K
    L = -(ustar**3) / (0.4 * 9.81 * (wT_flux + eps))

    if z_eff is not None and np.isfinite(L) and L != 0:
        stab = z_eff / L
    else:
        stab = np.nan

    return TurbulentFluxes(ustar=ustar, Hs=Hs, Le=Le, Fc=Fc, L=L, stab=stab)


# ---------------------------------------------------------------------------
# Quadrant analysis
# ---------------------------------------------------------------------------


def quadrant_analysis(w: np.ndarray, c: np.ndarray) -> QuadrantFlux:
    """
    Relative importance of ejections and sweeps on scalar vertical flux.

    Uses the quadrant-hole method to decompose the w'c' covariance into
    contributions from each of the four quadrants.

    Parameters
    ----------
    w : ndarray
        Vertical velocity time series [m s⁻¹].
    c : ndarray
        Scalar time series (e.g. temperature [K] or humidity).

    Returns
    -------
    QuadrantFlux
        delta_so: (sweeps - ejections) / total flux
        d_time  : fractional time in sweep state minus ejection state
    """
    wn = (w - w.mean()) / w.std()
    cn = (c - c.mean()) / c.std()
    rwc = np.mean(wn * cn)
    f_total = np.sum(wn * cn) + np.finfo(float).eps

    q1 = (wn > 0) & (cn > 0)
    q2 = (wn < 0) & (cn > 0)
    q3 = (wn < 0) & (cn < 0)
    q4 = (wn > 0) & (cn < 0)

    fq = {
        i: np.sum(wn[m] * cn[m]) if m.any() else 0.0
        for i, m in enumerate([q1, q2, q3, q4], start=1)
    }
    sz = {i: m.sum() for i, m in enumerate([q1, q2, q3, q4], start=1)}
    total = sum(sz.values())

    if rwc > 0:
        delta_so = (fq[3] - fq[1]) / f_total
        d_time = (sz[3] - sz[1]) / total
    else:
        delta_so = (fq[2] - fq[4]) / f_total
        d_time = (sz[2] - sz[4]) / total

    return QuadrantFlux(delta_so=delta_so, d_time=d_time)


# ---------------------------------------------------------------------------
# Turbulence run analysis
# ---------------------------------------------------------------------------


def _flatten_stationarity(stationarity: dict[str, dict]) -> dict:
    """
    Flatten nested stationarity output into a single-level dict.

    ``{'u': {'rvs': 0.12, ...}, 'w': {...}}``
    becomes
    ``{'rvs_u': 0.12, ..., 'rvs_w': ...}``
    """
    flat = {}
    for col, metrics in stationarity.items():
        for metric, value in metrics.items():
            # Shorten 'stationary' → 'stat' to keep column names concise
            flat[f"{metric}_{col}"] = value
    return flat


RunID = TypeVar("RunID")


def process_run(
    run_id: RunID,
    load_raw_data: Callable[[RunID], pd.DataFrame],
    *,
    z_eff: float,
    delta_t: float,
    preprocessing: Sequence[Callable[[pd.DataFrame], pd.DataFrame]] = (),
    rho_mean: float | None = None,
    T_raw: str | None = None,
    wind_cols: tuple[str, str] = ("ur", "vr"),
    stationarity_params: dict | None = None,
) -> tuple[pd.DataFrame, dict] | None:
    """
    Process a single turbulence run through preprocessing, flux estimation,
    and diagnostic statistics.

    The function performs:
    1. Data loading
    2. Sequential preprocessing pipeline
    3. Flux computation (eddy covariance-based)
    4. Turbulence diagnostics (time scales, stationarity)
    5. Summary statistics extraction

    Parameters
    ----------
    run_id : RunID
        Identifier of the run to process.
    load_raw_data : Callable[[RunID], pd.DataFrame]
        Function that loads raw time-series data for a given run_id.
    z_eff : float
        Effective measurement height above displacement height [m].
    delta_t : float
        Sampling interval [s].
    preprocessing : sequence of callables
        Ordered list of preprocessing steps. Each must satisfy:
            DataFrame → DataFrame

        Example:
        [
            partial(despike, cols=[...]),
            rotate_to_mean_flow,
            partial(apply_high_pass, cols=[...], dt=delta_t, cutoff_freq=...),
        ]
    rho_mean : float | None, optional
        Mean air density [kg/m³]. If None, inferred inside flux routine.
    T_raw : str | None
        Column name for raw temperature data (optional). Needed for the Monin-Obukhov length computation
         only if the preprocessing step applies a high-pass.
    wind_cols : tuple[str, str], default=("ur", "vr")
        Column names of rotated horizontal wind components.
        Used for mean wind speed diagnostic.
    stationarity_params : dict | None, optional
        Configuration for stationarity testing. Expected keys:
            - "cols": list[str]
                Variables used for stationarity check
            - "n_subwindows": int
                Number of equal sub-windows for stationary test (Foken & Wichura, 1996)
            - "upper_tau": float | None
                Hard upper lag limit [s] for the SF₂ plateau window.  If ``None
            - "int_scale_multiplier": float | None
                Factor applied to the integral timescale Γ₀ to define the upper-lag
                limit if upper_tau is not provided to check whether SF₂ has plateaued or not

    Returns
    -------
    tuple[pd.DataFrame, dict] | None
        - cleaned DataFrame after preprocessing
        - dictionary of derived statistics

        Returns None if data loading fails.
    """

    try:
        run = load_raw_data(run_id)
    except Exception as e:
        print(f"WARNING: {run_id} failed - skipping: {e}")
        return None

    hp_filtered = any(
        isinstance(p, partial) and p.func is apply_high_pass for p in preprocessing
    )
    if hp_filtered and T_raw is None:
        raise ValueError(
            "T_raw must be provided if preprocessing includes a high-pass filter."
        )

    # -------------------------
    # mean wind speed
    # -------------------------
    u_col, v_col = wind_cols
    umean = np.sqrt(run[u_col].mean() ** 2 + run[v_col].mean() ** 2)

    # -------------------------
    # preprocessing pipeline
    # -------------------------
    for step in preprocessing:
        run = step(run)

    # -------------------------
    # flux computation
    # -------------------------
    fluxes = compute_turbulent_fluxes(
        run, z_eff=z_eff, rho_mean=rho_mean, T_raw=T_raw if hp_filtered else None
    )

    # -------------------------
    # turbulence time scale
    # -------------------------
    eps = np.finfo(float).eps
    TL = 0.1 * (fluxes.ustar / (umean + eps)) * (1 / 0.855e-4)

    # -------------------------
    # integral time scales
    # -------------------------
    int_scale = {
        f"IntSc_{key}": acf_and_integral_scale(run[key], delta_t)[2]
        for key in ["ur", "w", "T"]
    }

    # -------------------------
    # stationarity check
    # -------------------------
    stationarity = {}
    if stationarity_params is not None:
        stationarity = check_stationarity(
            run,
            cols=stationarity_params["cols"],
            delta_t=delta_t,
            n_subwindows=stationarity_params["n_subwindows"],
            upper_tau=stationarity_params["upper_tau"],
            # int_scale_multiplier=stationarity_params["int_scale_multiplier"],
        )

    # -------------------------
    # output stats
    # -------------------------
    stats = dict(
        run_id=run_id,
        Umean=umean,
        stab=fluxes.stab,
        L=fluxes.L,
        ustar=fluxes.ustar,
        TL=TL,
        Hs=fluxes.Hs,
        Le=fluxes.Le,
        Fc=fluxes.Fc,
        **int_scale,
        **_flatten_stationarity(stationarity),
    )

    return run, stats


def process_all_runs(
    fnames: list[RunID],
    load_raw_data: Callable[[RunID], pd.DataFrame],
    *,
    z_eff: float,
    delta_t: float,
    preprocessing: Sequence[Callable[[pd.DataFrame], pd.DataFrame]] = (),
    rho_mean: float | None = None,
    T_raw: str | None = None,
    wind_cols: tuple[str, str] = ("ur", "vr"),
    stationarity_params: dict | None = None,
    n_workers: int | None = None,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """
    Parallel processing of multiple turbulence runs.

    This function distributes `process_run` across multiple workers and
    aggregates:
    - cleaned datasets
    - derived statistics

    Parameters
    ----------
    fnames : list[str]
        List of run identifiers (file names or run IDs).
    load_raw_data : Callable[[RunID], pd.DataFrame]
        Loader function for raw data.
    z_eff : float
        Effective measurement height [m].
    delta_t : float
        Sampling interval [s].
    preprocessing : sequence of callables
        Shared preprocessing pipeline applied to all runs.
    rho_mean : float | None
        Mean density (optional).
    T_raw : str | None
        Column name for raw temperature data (optional). Needed for the Monin-Obukhov length computation
         only if the preprocessing step applies a high-pass.
    wind_cols : tuple[str, str]
        Wind component columns used for diagnostics.
    stationarity_params : dict | None
        Stationarity configuration shared across runs.
    n_workers : int | None
        Number of parallel workers. If None, inferred from:
        - SLURM_CPUS_PER_TASK
        - or os.cpu_count()

    Returns
    -------
    cleaned : list[pd.DataFrame]
        Preprocessed datasets for each successful run.
    summaries : pd.DataFrame
        Tabular summary of all run statistics.
    """

    n_jobs = (
        n_workers
        if n_workers is not None
        else int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    )
    n_jobs = min(n_jobs, len(fnames))

    logger.info(f"Processing {len(fnames)} runs with {n_jobs} workers.")

    worker = partial(
        process_run,
        load_raw_data=load_raw_data,
        z_eff=z_eff,
        delta_t=delta_t,
        preprocessing=preprocessing,
        rho_mean=rho_mean,
        T_raw=T_raw,
        wind_cols=wind_cols,
        stationarity_params=stationarity_params,
    )

    parallel = Parallel(n_jobs=n_jobs, return_as="generator")

    results = []
    for r in tqdm(
        parallel(delayed(worker)(f) for f in fnames),
        total=len(fnames),
    ):
        if r is not None:
            results.append(r)

    cleaned = [run for run, _ in results]
    summaries = pd.DataFrame([s for _, s in results])

    return cleaned, summaries
