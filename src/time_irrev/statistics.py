"""
statistics.py
-------------
Statistical tools for turbulence time series.

Functions
---------
acf_and_integral_scale : Compute the ACF and Eulerian integral timescale.
check_stationarity     : Structure-function stationarity test.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from statsmodels.tsa.stattools import acf
import warnings


def acf_and_integral_scale(
    x: np.ndarray,
    delta_t: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """
    Estimate the autocorrelation function and the integral timescale.

    The integral scale Γ₀ is computed as the area under the ACF from lag 0
    to the first zero-crossing. If the ACF never crosses zero, it integrates over the entire range and issue a warning.

        Γ₀ = ∫₀^{τ*} ρ(τ) dτ

    where τ* is the first lag at which ρ < 0.

    Parameters
    ----------
    x : ndarray, shape (N,)
        Normalised (zero-mean, unit-variance) time series.
    delta_t : float
        Sampling interval [s or consistent time unit].

    Returns
    -------
    autocorr : ndarray
        Autocorrelation coefficients at lags 0, 1, …, nlags.
    lags : ndarray
        Physical lag values [same unit as delta_t].
    integral_scale : float
        Integral timescale Γ₀.
    first_zero_crossing : int
        Lag index of the first negative autocorrelation.

    """
    nlags = 2 ** int(np.log2(len(x)))
    autocorr = acf(x, missing="conservative", nlags=nlags)
    lags = np.arange(len(autocorr)) * delta_t

    neg_idx = np.where(autocorr < 0)[0]
    if len(neg_idx) > 0:
        first_zero_crossing = int(neg_idx[0])
    else:
        first_zero_crossing = len(autocorr)
        warnings.warn(
            "Autocorrelation never crosses zero. Integral scale may be overestimated.",
        )

    integral_scale = trapezoid(
        autocorr[:first_zero_crossing], lags[:first_zero_crossing]
    )
    return autocorr, lags, integral_scale, first_zero_crossing


def check_stationarity(
    run: "pd.DataFrame",
    cols: list[str],
    delta_t: float,
    upper_tau: float | None = None,
    n_subwindows: int = 6,
    int_scale_multiplier: float = 15.0,
) -> dict[str, dict]:
    """
    Test stationarity of turbulent time series by combining two complementary
    criteria:

      (1) **Foken-Wichura (1996) running-variance stationarity (RVS) test**:
          Partitions the run into ``n_subwindows`` equal sub-windows, computes
          the variance of each, and compares their mean to the full-run
          variance.  Sensitive to variance non-stationarity (drifting σ²).

      (2) **SF₂ fractional-drift test** (slope criterion):
          Fits a linear trend to the second-order structure function SF₂(τ)
          over the plateau region [5Γ₀, τ_upper] and checks whether the
          fractional drift over that window, defined as:
          |slope| * (τ_max - τ_min) / mean(SF₂_tail)
          is small.  For a stationary process SF₂(τ) must asymptote to 2σ²; a
          non-zero slope indicates a drifting autocovariance structure.

    Both tests must pass for a variable to be classified as stationary.
    If the plateau window is too short to be tested (i_start ≥ i_end), the
    SF₂ result falls back to the RVS result (inconclusive).

    Parameters
    ----------
    run : pd.DataFrame
        DataFrame containing the time series for one run.  Each column in
        ``cols`` is tested independently.
    cols : list of str
        Column names to test (e.g. ``['u', 'v', 'w', 'T']``).
    delta_t : float
        Sampling interval [s]
    upper_tau : float or None
        Hard upper lag limit [s] for the SF₂ plateau window.  If ``None``
        (recommended), the limit is set adaptively per variable as::

            tau_upper = min(int_scale_multiplier * Γ₀, run_length / 3)

        The ``run_length / 3`` cap prevents the SF₂ from being evaluated at
        lags so large that only a handful of pairs contribute, inflating
        sampling noise.  A fixed value (e.g. 300 s) can be supplied for
        comparability across datasets.
    n_subwindows : int
        Number of equal sub-windows for the RVS test.  Foken & Wichura
        (1996) use 6 x 5-min windows for a standard 30-min run.  For
        shorter runs reduce accordingly (e.g. 3 windows for a 10-min run).
        Must satisfy ``len(x) >= 2 * n_subwindows``.
    int_scale_multiplier : float
        Factor applied to the integral timescale Γ₀ to define the upper-lag limit.
        Default 15.  Values of 10-20 are
        standard in the literature; smaller values risk evaluating SF₂
        before it has plateaued, while larger values may push τ_upper beyond
        run_length / 3.

    Returns
    -------
    dict[str, dict]
        Mapping ``col → result_dict`` with keys:
        ``'rvs'`` : float
            Running-variance stationarity index (Foken & Wichura 1996).
            Dimensionless; threshold 0.30 (flag-1) / 0.50 (flag-2).
        ``'sf2fd'`` : float
            Fractional drift of SF₂ over the plateau window (dimensionless).
            ``nan`` when the plateau window is inconclusive.

    Notes
    -----
    - The signal is z-scored before both tests so that the SF₂ plateau
      target is exactly 2 (= 2σ² with σ = 1) and the RVS ratio is
      unaffected by the mean wind speed or temperature offset.
    - ``sf2fd`` uses ``abs(slope)`` so that both an upward trend
      (variance growing — classic non-stationarity from mesoscale
      disturbances) and a downward trend (variance decaying — e.g.
      instrument warm-up drift or abrupt wind-speed drop) are penalised
      equally.

    References
    ----------
    Foken, T. & Wichura, B. (1996). Tools for quality assessment of
        surface-based flux measurements. *Agricultural and Forest
        Meteorology*, 78(1-2), 83-114.
        https://doi.org/10.1016/0168-1923(95)02248-1
    """
    run_length = len(run) * delta_t  # total run duration [s]
    result: dict[str, dict] = {}

    for col in cols:
        x = run[col].dropna().values

        if len(x) < 2 * n_subwindows:
            result[col] = dict(
                rvs=np.nan,
                sf2fd=np.nan,
            )
            continue

        # --- zero-mean, unit variance ---
        x_norm = (x - x.mean()) / x.std(ddof=1)

        # --- Estimate integral timescale Γ₀ ---
        _, _, int_scale, _ = acf_and_integral_scale(x_norm, delta_t)
        int_scale = max(int_scale, delta_t)  # guard against zero or negative

        # ------------------------------------------------------------------
        # (1) Foken–Wichura RVS test
        # Partition into n_subwindows equal blocks; compare mean sub-window
        # variance to the full-run variance (Foken & Wichura 1996, eq. 1).
        # ------------------------------------------------------------------
        sub_len = len(x_norm) // n_subwindows
        sub_vars = np.array(
            [
                x_norm[i * sub_len : (i + 1) * sub_len].var(ddof=1)
                for i in range(n_subwindows)
            ]
        )
        full_var = x_norm.var(ddof=1)
        rvs = abs(full_var - sub_vars.mean()) / full_var if full_var > 0 else np.inf

        # ------------------------------------------------------------------
        # (2) SF₂ fractional-drift test
        # Plateau window: [3Γ₀, τ_upper].  The lower bound 3Γ₀ ensures the
        # ACF has decayed to near zero before the plateau check begins.
        # ------------------------------------------------------------------
        if upper_tau is None:
            tau_upper = min(int_scale_multiplier * int_scale, run_length / 3.0)
        else:
            tau_upper = min(upper_tau, run_length / 3.0)

        i_start = max(1, int(5.0 * int_scale / delta_t))
        i_end = int(tau_upper / delta_t)

        if i_start >= i_end:
            # Plateau window is empty: integral scale too large relative to
            # the run length.  SF₂ test is inconclusive; defer to RVS.
            sf2_frac_drift = np.nan
        else:
            i_values = np.arange(i_start, i_end)
            lags_s = i_values * delta_t  # physical lag axis [s]

            sf2 = np.array(
                [np.mean((x_norm[idx:] - x_norm[:-idx]) ** 2) for idx in i_values]
            )

            # Linear fit over the full plateau window
            coeff = np.polyfit(lags_s, sf2, 1)
            sf2_tail_slope = coeff[0]  # [σ²/s = s⁻¹]]
            sf2_tail_mean = np.mean(sf2)

            # Fractional drift: fraction of the mean plateau level that the
            # SF₂ drifts linearly across the entire fit window.
            # Dimensionless; analogous to the RVS ratio.
            # abs() penalises both upward (growing variance) and downward
            # (decaying variance) trends equally.
            delta_tau = lags_s[-1] - lags_s[0]
            sf2_frac_drift = (
                abs(sf2_tail_slope) * delta_tau / sf2_tail_mean
                if sf2_tail_mean > 0
                else np.inf
            )

        result[col] = dict(
            rvs=float(rvs),
            sf2fd=float(sf2_frac_drift),
        )
    return result
