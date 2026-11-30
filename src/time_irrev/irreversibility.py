"""
irreversibility.py
------------------
Time-irreversibility metrics for scalar turbulence time series.

All metrics compare the forward-time probability structure of a time series
with its time-reversed counterpart.  A value of zero indicates reversibility
(e.g. a Gaussian white-noise process).

Zeros (dry intervals) and active pairs are always identified on the raw series.
The metrics are then computed on the normalized series, which by default is
demeaned and scaled to unit variance (normalize="standard"); normalize="nonzero"
instead divides the raw series by the standard deviation of its nonzero values
without demeaning. Demeaning must therefore NOT be applied before calling
compute_scalewise_irrev, otherwise the zeros can no longer be identified.

With exclude_zero_pairs=True, compute_scalewise_irrev returns the metrics on
active pairs (zero-zero pairs excluded) under the plain keys and, alongside,
the same metrics on all pairs under the keys "<metric>_all".

Metrics implemented
-------------------
kl_divergence_conditioned   : KL divergence of conditional increment PDFs
copula_hellinger_distance   : Copula-based Hellinger distance between
                              C(u₁,u₂) and C(u₂,u₁).
lawrance_coefficient        : Correlation asymmetry R(X²,X_τ) - R(X,X²_τ).
increment_skewness          : Third moment of increments ⟨(X_{t+τ}-Xₜ)³⟩.
compute_scalewise_irrev    : Full multi-scale analysis returning all metrics.

References
----------
Lawrance (1991). Directionality and reversibility in time series, Intern. Stat. Rev.
Muller et al. (2017), Temporal asymmetry in precipitation time series and its influence on flow simulations in combined sewer systems,  Adv. Water Resour.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

from .config import N_BINS_X, N_BINS_DX, N_BINS_COPULA, EPS_SCALE
from .statistics import acf_and_integral_scale

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# KL-divergence estimator (state-conditioned increment histograms)
# ---------------------------------------------------------------------------


def _equal_width_edges(lo: float, hi: float, n_bins: int, rtol: float = 1e-9) -> np.ndarray:
    """
    Equal-width bin edges on [lo, hi] with a fixed convention for values that
    fall exactly on an interior edge: they always go to the upper bin.

    Quantized data (e.g. 0.2 mm tipping-bucket records) put many values and
    increments exactly on interior edges. Without this shift, floating-point
    rounding decides their bin, so the estimate would change under any
    rescaling or demeaning of the series. Interior edges are lowered by a
    tolerance far below the bin width; the outer edges are unchanged.
    """
    edges = np.linspace(lo, hi, n_bins + 1)
    edges[1:-1] -= rtol * (hi - lo) / n_bins
    return edges


def _state_index(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index 1..n_bins; the maximum goes to the last bin, as in np.histogram."""
    return np.clip(np.digitize(v, edges), 1, len(edges) - 1)


def kl_divergence_conditioned(
    data: np.ndarray,
    tau: int,
    n_bins_x: int = N_BINS_X,
    n_bins_dx: int = N_BINS_DX,
) -> float:
    """
    Estimate the two-point relative entropy <Z_tau> (Supplement Eq. S4),
    i.e. the KL divergence between the forward and time-reversed laws of
    (x_t, x_{t+tau}), written in increment coordinates.

    The state range is split into *n_bins_x* equal-width bins I_j, and

        <Z_tau> = sum_j w_j * KL[ p(dx | x_t in I_j) || p~(dx | x_{t+tau} in I_j) ]

    where dx = (x_{t+tau} - x_t)/tau, w_j is the fraction of x_t in I_j, and
    p~ is the density of the reversed increment (x_t - x_{t+tau})/tau,
    conditioned on the END point x_{t+tau} in I_j. Conditioning the reversed
    increment on the end point makes this the exact two-point KL divergence;
    conditioning on the starting point would not.

    Within each state bin, both samples are binned on *n_bins_dx* equal-width
    bins spanning their common range. Increment bins with forward mass but no
    reversed mass (infinite log-ratio) are omitted, so the estimate is finite
    but not guaranteed to be non-negative. The population value is 0 for a
    reversible process; the estimate carries a small finite-sample bias.
    The estimator is invariant to rescaling of `data` by a positive constant.

    Parameters
    ----------
    data : ndarray, shape (N,)
    tau : int
        Lag in samples.
    n_bins_x, n_bins_dx : int
        Number of state and increment bins.

    Returns
    -------
    float
    """
    x = data[:-tau]
    x_tau = data[tau:]
    dx = (x_tau - x) / tau

    x_bins = _equal_width_edges(
        min(x.min(), x_tau.min()), max(x.max(), x_tau.max()), n_bins_x
    )
    x_idx = _state_index(x, x_bins)
    x_tau_idx = _state_index(x_tau, x_bins)

    kl = 0.0
    for j in range(1, n_bins_x + 1):
        xi_pmf = (x_idx == j).sum() / len(x)
        if xi_pmf == 0:
            continue

        cond_dx = dx[x_idx == j]
        cond_dx_rev = -dx[x_tau_idx == j]

        if len(cond_dx) == 0 or len(cond_dx_rev) == 0:
            continue

        lo = min(cond_dx.min(), cond_dx_rev.min())
        hi = max(cond_dx.max(), cond_dx_rev.max())
        dx_bins = _equal_width_edges(lo, hi, n_bins_dx)

        fwd, _ = np.histogram(cond_dx, dx_bins)
        rev, _ = np.histogram(cond_dx_rev, dx_bins)

        if fwd.sum() == 0 or rev.sum() == 0:
            continue

        p = fwd / fwd.sum()
        q = rev / rev.sum()

        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log(p / q)
        log_ratio = np.nan_to_num(log_ratio, nan=0.0, posinf=0.0, neginf=0.0)
        kl += np.dot(p, log_ratio) * xi_pmf

    return kl


# ---------------------------------------------------------------------------
# Copula helpers
# ---------------------------------------------------------------------------


def _weibull_copula(x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard Weibull plotting-position copula (rank / (N+1))."""
    r1 = np.argsort(np.argsort(x1))
    r2 = np.argsort(np.argsort(x2))
    return (r1 + 1) / (len(x1) + 1), (r2 + 1) / (len(x2) + 1)


def _intermittent_copula(
    x1: np.ndarray, x2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Modified copula for intermittent series.

    Uses dense ranking so that the zero-mass atom at zero maps to copula
    value 0 (Weibull position - 1 normalised card({x:x>0}) = max rank using "dense" ranking).
    """
    r1 = stats.rankdata(x1, method="dense")
    r2 = stats.rankdata(x2, method="dense")
    return (r1 - 1) / r1.max(), (r2 - 1) / r2.max()


def _hellinger_from_copulas(u1: np.ndarray, u2: np.ndarray, n_bins: int) -> float:
    """Hellinger distance H between the joint copula and its transpose."""
    hist_fwd, _, _ = np.histogram2d(u1, u2, bins=n_bins, range=[[0, 1], [0, 1]])
    hist_rev, _, _ = np.histogram2d(u2, u1, bins=n_bins, range=[[0, 1], [0, 1]])

    p = hist_fwd / hist_fwd.sum()
    q = hist_rev / hist_rev.sum()
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


# ---------------------------------------------------------------------------
# Public copula-based metric
# ---------------------------------------------------------------------------


def copula_hellinger_distance(
    x: np.ndarray,
    tau: int,
    intermittent: bool = True,
    eps_scale: float = EPS_SCALE,
    n_bins: int = N_BINS_COPULA,
) -> tuple[float, float]:
    """
    Copula-based Hellinger distance and asymmetry coefficient.

    Parameters
    ----------
    x : ndarray
    tau : int
        Lag in samples.
    intermittent : bool
        If True, use the modified copula suitable for zero-inflated series.
    eps_scale : float
        Scale of rank-breaking uniform jitter.
    n_bins : int
        Number of copula histogram bins per dimension.

    Returns
    -------
    hellinger : float
    asym_muller : float
        Third-moment asymmetry of (u₁ - u₂).
    """
    x = x.copy()

    if intermittent:
        active = x > 0
        if active.any():
            x[active] += eps_scale * np.random.uniform(0, 1, active.sum())
        u1, u2 = _intermittent_copula(x[:-tau], x[tau:])
    else:
        x += eps_scale * np.random.uniform(0, 1, len(x))
        u1, u2 = _weibull_copula(x[:-tau], x[tau:])

    hellinger = _hellinger_from_copulas(u1, u2, n_bins)
    asym_muller = float(np.mean((u1 - u2) ** 3))
    return hellinger, asym_muller


# ---------------------------------------------------------------------------
# Lawrance correlation-asymmetry coefficient
# ---------------------------------------------------------------------------


def lawrance_coefficient(x: np.ndarray, tau: int) -> float:
    """
    Lawrance (1991) time-irreversibility coefficient.

        R_τ = corr(X², X_{t+τ}) - corr(X_t, X²_{t+τ})

    Parameters
    ----------
    x : ndarray
    tau : int

    Returns
    -------
    float
    """
    r_fwd = np.corrcoef(x[:-tau] ** 2, x[tau:])[0, 1]
    r_bwd = np.corrcoef(x[:-tau], x[tau:] ** 2)[0, 1]
    return float(r_fwd - r_bwd)


def increment_skewness(x: np.ndarray, tau: int) -> float:
    """
    Third moment of τ-increments: ⟨(X_{t+τ} - Xₜ)³⟩.

    Non-zero for asymmetric increment PDFs, which signals irreversibility.
    Parameters
    ----------
    x : ndarray
    tau : int; is the lag in sample units
    """
    return float(np.mean((x[tau:] - x[:-tau]) ** 3))


# ---------------------------------------------------------------------------
# Full multi-scale analysis
# ---------------------------------------------------------------------------
def geometric_lags(start, stop, rel_step=0.02):
    """
    Generate logarithmically spaced integer lags with a fixed relative increment.
    Consecutive lags satisfy
        tau[i+1] ≈ (1 + rel_step) * tau[i],
    so that the relative spacing is approximately constant:
        (tau[i+1] - tau[i]) / tau[i] ≈ rel_step.

    This produces a uniform sampling on a logarithmic axis since
        Δlog10(tau) = log10(1 + rel_step),

    which is constant for all lags.

    The corresponding number of points per decade is
        N_decade = 1 / log10(1 + rel_step).

    Examples
    --------
    rel_step = 0.10  -> Δlog10 ≈ 0.0414  -> ~24 points/decade
    rel_step = 0.05  -> Δlog10 ≈ 0.0212  -> ~47 points/decade
    rel_step = 0.02  -> Δlog10 ≈ 0.0086  -> ~116 points/decade
    rel_step = 0.01  -> Δlog10 ≈ 0.0043  -> ~231 points/decade

    Parameters
    ----------
    start : int
        First lag.
    stop : int
        Maximum lag (inclusive).
    rel_step : float, default=0.02
        Relative increment between consecutive lags.

    Returns
    -------
    numpy.ndarray
        Monotonically increasing array of integer lags.
    """
    r = 1 + rel_step
    taus = [start]
    while taus[-1] < stop:
        taus.append(int(np.ceil(taus[-1] * r)))
    return np.unique(taus)


# Estimator settings used in the Supplement (Sect. S4, "Estimators").
# Passed explicitly so the SI figures do not depend on src/time_irrev/config.py.
N_BINS_X_SI = 10        # state bins for <Z_tau>
N_BINS_DX_SI = 10       # increment bins for <Z_tau>
N_BINS_COPULA_SI = 10   # copula histogram bins per dimension for H_tau
EPS_SCALE_SI = 1e-3     # tie-breaking jitter (in units of the raw signal, A = 1)

def active_pairs(x, tau):
    """True for lagged pairs (x_t, x_{t+tau}) with at least one nonzero value."""
    return (x[:-tau] != 0) | (x[tau:] != 0)


def lawrance_pairs(x0, x1):
    """Same formula as `lawrance_coefficient`, evaluated on the given pairs."""
    r_fwd = np.corrcoef(x0 ** 2, x1)[0, 1]
    r_bwd = np.corrcoef(x0, x1 ** 2)[0, 1]
    return float(r_fwd - r_bwd)


def kl_pairs(x0, x1, tau, n_bins_x=N_BINS_X_SI, n_bins_dx=N_BINS_DX_SI, reverse="end"):
    """
    Pair-based copy of `kl_divergence_conditioned`.

    reverse="end"   : reversed increment conditioned on the END point x_{t+tau}
                      (identical to the library estimator; exact two-point KL, Eq. S4).
    reverse="start" : reversed increment conditioned on the START point x_t, i.e. the
                      mirrored form p(-dx | x). Not a reversibility measure; used
                      only for the OU diagnostic (theory: 2 tanh(theta tau / 2)).
    """
    dx = (x1 - x0) / tau
    x_bins = _equal_width_edges(min(x0.min(), x1.min()), max(x0.max(), x1.max()), n_bins_x)
    x_idx = _state_index(x0, x_bins)
    rev_idx = _state_index(x1, x_bins) if reverse == "end" else x_idx

    kl = 0.0
    for j in range(1, n_bins_x + 1):
        xi_pmf = (x_idx == j).sum() / len(x0)
        if xi_pmf == 0:
            continue
        cond_dx = dx[x_idx == j]
        cond_dx_rev = -dx[rev_idx == j]
        if len(cond_dx) == 0 or len(cond_dx_rev) == 0:
            continue
        lo = min(cond_dx.min(), cond_dx_rev.min())
        hi = max(cond_dx.max(), cond_dx_rev.max())
        dx_bins = _equal_width_edges(lo, hi, n_bins_dx)
        fwd, _ = np.histogram(cond_dx, dx_bins)
        rev, _ = np.histogram(cond_dx_rev, dx_bins)
        if fwd.sum() == 0 or rev.sum() == 0:
            continue
        p = fwd / fwd.sum()
        q = rev / rev.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log(p / q)
        log_ratio = np.nan_to_num(log_ratio, nan=0.0, posinf=0.0, neginf=0.0)
        kl += np.dot(p, log_ratio) * xi_pmf
    return kl


def _pseudo_observations(x, tau, intermittent=True, eps_scale=EPS_SCALE_SI):
    """
    Jittered pseudo-observations (u1, u2) of the lagged pairs, exactly as in
    `copula_hellinger_distance`. Computed on the full series, so zeros map to
    u = 0 whichever pairs are later kept in the histogram.
    """
    x = np.array(x, dtype=float, copy=True)
    if intermittent:
        active = x > 0
        if active.any():
            x[active] += eps_scale * np.random.uniform(0, 1, active.sum())
        return _intermittent_copula(x[:-tau], x[tau:])
    x += eps_scale * np.random.uniform(0, 1, len(x))
    return _weibull_copula(x[:-tau], x[tau:])


def hellinger_pairs(x, tau, keep, intermittent=True,
                    eps_scale=EPS_SCALE_SI, n_bins=N_BINS_COPULA_SI):
    """
    `copula_hellinger_distance` restricted to the pairs selected by `keep`.
    Jitter and pseudo-observations are computed on the full series with the
    library helpers, so the retained pairs have the same (u1, u2) as in the
    library estimator; only the histogram is restricted.
    """
    u1, u2 = _pseudo_observations(x, tau, intermittent, eps_scale)
    return _hellinger_from_copulas(u1[keep], u2[keep], n_bins)



def compute_scalewise_irrev(
    x_raw: np.ndarray,
    tau_max: int | None = None,
    intermittent: bool = False,
    exclude_zero_pairs: bool = False,
    s3_active_pairs: bool = True,
    log_grid: bool = False,
    idx_integral: int | None = None,
    normalize: str = "standard",
) -> dict[str, np.ndarray | float]:
    """
    Compute all irreversibility metrics across lag grid.

    Parameters
    ----------
    x_raw : ndarray
        Raw time series (not demeaned). Zeros and active pairs are identified
        on x_raw, and H is computed from the ranks of x_raw; S3, R and <Z> are
        computed on the normalized series (see `normalize`).
    tau_max : int | None
        Maximum lag in sample units. If None, it will be computed based as N/3
    intermittent : bool
        Pass True to use the modified copula for zero-inflated series.
    exclude_zero_pairs : bool
        If True, the plain keys hold the metrics on active pairs (zero-zero
        pairs excluded) and the keys "<metric>_all" hold the same metrics on
        all pairs. If False, only the all-pair metrics are returned (plain keys).
    s3_active_pairs : bool
        Only used when exclude_zero_pairs is False: if True, "skewness" is
        divided by f_a (average over active pairs). "skewness_all" is always
        the plain average over all pairs.
    log_grid : bool
        Pass True to make the lag grid dense (step 1 sample) from 1 to the integral scale and
        then logarithmic (powers of 2) from the integral scale to tau_max.
    idx_integral : int
        Integral timescale Γ₀ in sample units. Used to define the lag grid if log_grid is True. idx_integral = int(int_scale / delta_t)
    normalize : {"standard", "nonzero"}
        "standard": (x_raw - mean) / std, zero mean and unit variance (default).
        "nonzero" : x_raw / std(x_raw[x_raw != 0]), not demeaned.
        Only S3 (scale) and R (mean) depend on this choice; <Z> and H do not.

    Returns
    -------
    dict with keys:
        ``scales``       - lag in sample units
        ``skewness``     - increment skewness
        ``rev_coeff``    - lawrance correlation coefficient
        ``kl_div``       - conditioned KL divergence
        ``hellinger``    - copula Hellinger distance
        ``active_frac``  - fraction f_a of active pairs at each lag
        and, if exclude_zero_pairs is True, ``skewness_all``, ``rev_coeff_all``,
        ``kl_div_all``, ``hellinger_all`` (all pairs, zero-zero pairs included).
    """
    x_raw = np.asarray(x_raw, dtype=float)
    tau_max = len(x_raw) // 3 if tau_max is None else tau_max
    if log_grid:
        if idx_integral is None:
            raise ValueError("idx_integral must be provided for log_grid=True")
        if idx_integral > 0:
            i_values = np.concatenate(
                [
                    np.arange(1, 2 * idx_integral + 1),
                    geometric_lags(2 * idx_integral + 1, tau_max, rel_step=0.05),
                ])
        else:
            # If integral scale < Sampling resolution
            i_values = geometric_lags(1, tau_max, rel_step=0.05)
        i_values = i_values[i_values < tau_max]
    else:
        i_values = np.arange(1, tau_max)
    # Normalized copy for S3, R and <Z>; zeros are always taken from x_raw below.
    if normalize == "standard":
        x = (x_raw - x_raw.mean()) / x_raw.std()
    elif normalize == "nonzero":
        x = x_raw / np.std(x_raw[x_raw != 0])
    else:
        raise ValueError(f"Unknown normalize='{normalize}'")

    metrics = ["skewness", "rev_coeff", "kl_div", "hellinger"]
    keys = metrics + ["active_frac"]
    if exclude_zero_pairs:
        keys += [m + "_all" for m in metrics]
    out: dict[str, list] = {k: [] for k in keys}
    scales = []

    for idx in i_values:
        idx = int(idx)
        if idx >= tau_max:
            break
        scales.append(idx)
        row = dict.fromkeys(keys, np.nan)  # stays NaN if this lag fails
        try:
            act = active_pairs(x_raw, idx)          # zeros of the raw signal
            f_a = act.mean()
            x0, x1 = x[:-idx], x[idx:]
            # One set of jittered pseudo-observations for both pair selections,
            # so that "hellinger" and "hellinger_all" differ only by the pairs used.
            u1, u2 = _pseudo_observations(x_raw, idx, intermittent, EPS_SCALE_SI)

            # All pairs (identical to the library estimators with SI settings)
            s3_all = float(np.mean((x1 - x0) ** 3))
            all_pairs = {
                "skewness": s3_all,
                "rev_coeff": lawrance_pairs(x0, x1),
                "kl_div": kl_pairs(x0, x1, idx),
                "hellinger": _hellinger_from_copulas(u1, u2, N_BINS_COPULA_SI),
            }

            if exclude_zero_pairs:
                # Active pairs only; S3 average over active pairs is exact
                # because zero-zero increments are 0.
                main = {
                    "skewness": s3_all / f_a,
                    "rev_coeff": lawrance_pairs(x0[act], x1[act]),
                    "kl_div": kl_pairs(x0[act], x1[act], idx),
                    "hellinger": _hellinger_from_copulas(u1[act], u2[act], N_BINS_COPULA_SI),
                }
                main.update({m + "_all": v for m, v in all_pairs.items()})
            else:
                main = dict(all_pairs)
                if s3_active_pairs:
                    main["skewness"] = s3_all / f_a
            main["active_frac"] = f_a
            row.update(main)
        except Exception:  # Degenerate lags
            logger.debug("Lag %d failed; metrics set to NaN.", idx, exc_info=True)
        for k in keys:
            out[k].append(row[k])

    return {"scales": np.asarray(scales), **{k: np.asarray(v) for k, v in out.items()}}


# ---------------------------------------------------------------------------
# Per-run analysis
# ---------------------------------------------------------------------------
def analyse_run(
    run: pd.DataFrame,
    delta_t: float,
    analysis_vars: list[str],
    int_scale: float | None = None,
    log_grid: bool = False,
    exclude_zero_pairs: bool = False,
    s3_active_pairs: bool = True,
    normalize: str = "standard",
) -> dict[str, dict]:
    """
    Compute irreversibility metrics for one run. The raw series is passed to
    `compute_scalewise_irrev`, which identifies zeros on it and normalizes
    internally (see `normalize` there).
    If *int_scale* is provided (e.g. int_scale of w), it will be used for the lag grid; otherwise, it
    will be computed from the data for each variable separately.

    Returns a dict mapping variable name → result dict.
    # scales.append(idx * delta_t / int_scale) # Normalised lag τ/Γ₀ where τ = idx * delta_t
    """

    run_results: dict[str, dict] = {}

    for var in analysis_vars:
        x = run[var].values  # raw: do not demean here, zeros are identified on it

        if int_scale is None:
            _, _, var_int_scale, _ = acf_and_integral_scale(x, delta_t)
        else:
            var_int_scale = int_scale

        idx_integral = int(var_int_scale / delta_t)
        tm = 31 if exclude_zero_pairs else 101
        tau_max = min(tm * idx_integral, len(x) // 3)

        run_results[var] = compute_scalewise_irrev(
            x, tau_max=tau_max, intermittent=True,
            log_grid=log_grid, idx_integral=idx_integral,
            exclude_zero_pairs = exclude_zero_pairs,
            s3_active_pairs = s3_active_pairs,
            normalize=normalize,
        )
        run_results[var]["int_scale"] = var_int_scale

        if var in ("T", "PRCP"):
            # Same settings as the original series, so the reference is comparable
            run_results[var + "_perm"] = compute_scalewise_irrev(
                np.random.permutation(x), tau_max=tau_max, intermittent=True,
                log_grid=log_grid, idx_integral=idx_integral,
                exclude_zero_pairs=exclude_zero_pairs,
                s3_active_pairs=s3_active_pairs,
                normalize=normalize,
            )
            run_results[var + "_perm"]["int_scale"] = var_int_scale

    return run_results


# ---------------------------------------------------------------------------
# Parallel analysis
# ---------------------------------------------------------------------------
RunID = TypeVar("RunID")


def _process_single_run(
    run_id: RunID,
    delta_t: float,
    analysis_vars: list[str],
    load_run: Callable[[RunID], pd.DataFrame],
    log_grid: bool = False, 
    int_scale: float | None = None,
    exclude_zero_pairs: bool = False,
    s3_active_pairs: bool = True,
) -> tuple[RunID, dict[str, Any] | None]:
    """
    Load and analyse a single run.

    Parameters
    ----------
    run_id
        Identifier of the run to process.
    delta_t
        Sampling interval.
    load_run
        Callable taking a run ID and returning a DataFrame whose index is a
        DatetimeIndex and whose columns contain the variables to analyse.
    """
    try:
        run = load_run(run_id)

        result = analyse_run(
            run,
            delta_t=delta_t,
            analysis_vars=analysis_vars,
            int_scale=int_scale, 
            log_grid=log_grid,
            exclude_zero_pairs = exclude_zero_pairs,
            s3_active_pairs = s3_active_pairs,
        )
        result["run_id"] = run_id
    except Exception:
        logger.exception(f"Run {run_id} failed and was skipped.")
        return run_id, None
    return run_id, result


def irreversibility_analysis(
    run_ids: list[RunID],
    delta_t: float,
    analysis_vars: list[str],
    load_run: Callable[[RunID], pd.DataFrame],
    n_workers: int | None = None,
    log_grid: bool = False,
    int_scales: dict[RunID, float] | None = None,
    exclude_zero_pairs: bool = False,
    s3_active_pairs: bool = True,
) -> list[dict[str, Any]]:
    """
    Run the irreversibility analysis for a batch of runs in parallel.


    Parameters
    ----------
    run_ids : list of int
        Identifiers of the runs to process, as used by `load_run`.
    n_workers : int or None
        Number of worker processes. If None, uses `SLURM_CPUS_PER_TASK`
        if set, otherwise the machine's total CPU count.

    Returns
    -------
    list of dict
        One result per successfully processed run, in the same order as
        `run_ids` (failed runs are simply omitted). Failures are logged,
        including which `run_id`s failed.
    """
    n_jobs = (
        n_workers
        if n_workers is not None
        else int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    )
    n_jobs = min(n_jobs, len(run_ids))
    logger.info(f"Processing {len(run_ids)} runs with {n_jobs} workers.")

    raw_results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_process_single_run)(run_id, delta_t, analysis_vars, load_run, log_grid, int_scales[run_id] if int_scales is not None else None,exclude_zero_pairs, s3_active_pairs)
        for run_id in run_ids
    )

    results, failed_ids = [], []
    for run_id, result in raw_results:
        (results if result is not None else failed_ids).append(
            result if result is not None else run_id
        )

    if failed_ids:
        logger.warning(f"{len(failed_ids)}/{len(run_ids)} run(s) failed: {failed_ids}")

    return results