"""
Precipitation specific analysis functions integral scale estimation
"""


from typing import Any, TypeVar
from collections.abc import Callable

import pandas as pd
import numpy as np
import pywt
import piecewise_regression
from scipy.signal import welch
from scipy.integrate import quad
from scipy.optimize import curve_fit, least_squares
from .statistics import acf_and_integral_scale
from pathlib import Path
from joblib import Parallel, delayed

import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

RunID = TypeVar("RunID")
_HAAR = pywt.Wavelet("haar")

def wavelet_psd(wT, scales, delta_t, angular=True, nan_safe=False):
    """
    Compute the wavelet power spectral density E(K) where k is the wave number
    Parameters:
    wT: [wT1, wT2, ..., wT_levels] where wTi corresponds to the ith level (increasing scale)
    scales: corresponding scales in the time unit
    delta_t: Measurement spacing in physical space. Inverse of sampling frequency
    nan_safe: If True, average only over the finite coefficients at each level
        (np.nanmean instead of np.mean). Required for seasonally masked series,
        where out-of-season samples are set to NaN before the transform: the NaNs
        spread through the filter bank, so a plain np.mean returns NaN for every
        level. Levels that are entirely NaN (fully masked, i.e. the coarse scales
        exceeding the season length) still yield NaN and are meant to be dropped
        downstream by the caller's psd > 0 filter.

    Return:
    psk: Power spectral density
    K: scale

    """
    C = 2 * np.pi if angular else 1
    K = (C / scales) if angular else (1 / scales)
    mean = np.nanmean if nan_safe else np.mean
    psd = [
        mean(w**2) * delta_t / (C * np.log(2)) for w in wT
    ]  # Power spectral density (Energy in each wavenumber band dK)
    return np.asarray(psd), np.asarray(K)


def fourier_psd(x, delta_t, window="hann", nperseg=1024, angular=True):
    """
    Computes the Fourier power density spectrum
    Return:
    psd: power density spectrum
    K: Wave number

    """
    C = 2 * np.pi if angular else 1
    f, P = welch(x, window=window, nperseg=nperseg, fs=1)  # fs=assumed to 1
    K = C * f * (1 / delta_t)
    psd = P * delta_t / C  # psd = E/dK where dK = 2*np.pi*df*(1/delta_t)
    return np.asarray(psd), np.asarray(K)


def wavelet_transform(x, psi, delta_t, mode="per", useful_max_level=True):
    """
    Compute the discrete wavelet transform up to N levels, according to a dyadic scale arrangement, where N = np.floor(np.log2(len(x)))
    Parameters:
        x (array-like): Data
        psi (pywt Wavelet)
        delta_t: Measurement spacing in physical space. Inverse of sampling frequency
        mode: Mode for the boundary in pywt.wavedec
        useful_max_level: If True, stop decomposition when the signal becomes shorter than the FIR filter length
    Returns:
        wT: [wT1, wT2, ..., wT_levels] where wTi corresponds to the ith level (increasing scale)
        scales: corresponding scales in the time unit
    """
    J = (
        pywt.dwt_max_level(data_len=len(x), filter_len=psi.dec_len)
        if useful_max_level
        else int(np.log2(len(x)))
    )
    wT = pywt.wavedec(x, psi, level=J, mode=mode)[::-1][:-1]
    scales = 2 ** (np.arange(1, J + 1)) * delta_t
    return wT, scales


def lorentzian(x, A, B, c):
    """
    Calculate the Lorentzian function.
    Args:
        x: Input values
        A: Amplitude parameter
        B: scale parameter
        c: Power law exponent

    Returns:
        np.ndarray: Lorentzian function values
    """
    return A / (1 + (x / (B + 1e-15)) ** c)


def fit_psd_power_law(psd, K, integral_scale, angular=True):
    """
    Fit a power law to the power spectral density using piecewise regression in log-log space
    Args:
        psd: Power spectral density values
        K: Wavenumber values
        integral_scale: Integral scale parameter

    Returns:
        tuple: (power law exponent, confidence interval, breakpoint)
    """
    x = np.log10(K)
    y = np.log10(psd)
    C = 2 * np.pi if angular else 1
    pw_fit = piecewise_regression.Fit(
        x, y, n_breakpoints=1, start_values=[np.log10(C / integral_scale)]
    )
    results = pw_fit.get_results()["estimates"]

    c = results["alpha2"]["estimate"]
    c_ci = results["alpha2"]["confidence_interval"]
    breakpt = results["breakpoint1"]["estimate"]

    return c, c_ci, breakpt



def _fit_lorentzian(
    psd, K, params_init, integral_limit, return_err=True, bootstrap_samples=1000
):
    """Fit a Lorentzian in log-space with an AUC = 1 refinement step."""
    psd, K = np.asarray(psd), np.asarray(K)

    def log_lorentzian(params, u):
        A, B, c = params
        eps = 1e-15
        return np.log(max(A, eps)) - np.logaddexp(
            0, c * (u - np.log(max(B, eps)))
        )

    popt, pcov = curve_fit(
        lambda u, A, B, c: log_lorentzian((A, B, c), u),
        np.log(K),
        np.log(psd),
        p0=params_init,
    )

    def residuals(p, K, psd):
        p = p[0]
        integral = quad(
            lambda f: lorentzian(f, popt[0], p, popt[2]), *integral_limit, epsrel=1e-9
        )[0]
        penalization = abs(1 - integral) * 10000
        return (
            np.log(psd)
            - log_lorentzian((popt[0], p, popt[2]), np.log(K))
            - penalization
        )

    out = least_squares(residuals, [popt[1]], args=(K, psd))

    params = {"A": popt[0], "B": out.x[0], "c": popt[2]}

    if not return_err:
        return params

    boot_params = []
    rng = np.random.default_rng()
    for _ in range(bootstrap_samples):
        indices = rng.integers(0, len(psd), size=len(psd))
        try:
            popt_r, _ = curve_fit(
                lambda u, A, B, c: log_lorentzian((A, B, c), u),
                np.log(K[indices]),
                np.log(psd[indices]),
                p0=(params["A"], params["B"], params["c"]),
            )
            boot_params.append(popt_r)
        except RuntimeError:
            continue

    boot_params = np.array(boot_params)
    boot_se = np.std(boot_params, axis=0)
    return params, boot_se


def _lorentzian_spectra(
    wavelets, integral_scale, fourier=None, return_err=False, angular=True
):
    """Lorentzian fitting with AUC = 1 soft constraint."""
    psd_w, K_w = map(np.asarray, wavelets)
    integral_limit = (min(K_w), max(K_w))
    psd_w, K_w = psd_w[:-1], K_w[:-1]

    C = 2 * np.pi if angular else 1

    c, _, breakpt = fit_psd_power_law(psd_w, K_w, integral_scale, angular=angular)
    params_init = [integral_scale * 4 / C, 10**breakpt, -c]

    res_w = _fit_lorentzian(
        psd_w,
        K_w,
        params_init,
        integral_limit=integral_limit,
        return_err=return_err,
        bootstrap_samples=1000,
    )

    if return_err:
        res_w[0]["breakpoint"] = 10**breakpt
    else:
        res_w["breakpoint"] = 10**breakpt

    if fourier is None:
        return res_w

    psd_F, K_F = map(np.asarray, fourier)
    mask = K_F < max(K_w)
    psd_F, K_F = psd_F[mask], K_F[mask]
    K_F[K_F == 0] = 1e-15

    wavelet_params = res_w[0] if return_err else res_w
    params_init = [wavelet_params["A"], wavelet_params["B"], wavelet_params["c"]]

    res_F = _fit_lorentzian(
        psd_F, K_F, params_init, return_err=return_err, bootstrap_samples=1000
    )

    return {"wavelet": res_w, "fourier": res_F}


def _single_station_lparam(
    run_id: RunID,
    prcp_folder: str | os.PathLike,
    delta_t: float,
) -> tuple[RunID, dict[str, Any] | None]:
    """
    Wrapper to parallelize `compute_spectra`
    Parameters
    ----------
    run_id
        Identifier of the run to process.
    delta_t
        Sampling interval.
    """
    try:
        x = pd.read_csv(prcp_folder / f"{run_id}.csv", usecols=["PRCP"])["PRCP"].to_numpy()
        x = (x - x.mean()) / x.std()
        _, _, int_scale_acf, _ = acf_and_integral_scale(x, delta_t)
        
        wT, tau = wavelet_transform(x, _HAAR, delta_t, mode="per")
        psd_w, K_w = wavelet_psd(wT, tau, delta_t, angular=False)

        result, perr = _lorentzian_spectra(
            (psd_w, K_w),
            integral_scale=int_scale_acf,
            return_err=True,
            angular=False,
        )
        result["station_id"] = run_id
        # area = quad(
        #     lambda f: lorentzian(f, result["A"], result["B"], result["c"]),
        #     min(K_w),
        #     max(K_w),
        #     epsrel=1e-9,
        # )[0] # Diagnostic

        
    except Exception:
        logger.exception(f"Run {run_id} failed and was skipped: {Exception}")
        return run_id, None

    return run_id, result


def compute_lparams(
    run_ids: list[RunID],
    prcp_folder: str | os.PathLike,
    delta_t: float,
    n_workers: int | None = None,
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
    if not isinstance(prcp_folder, (str, os.PathLike)):
        raise TypeError(
            f"prcp_folder must be a str or os.PathLike, got {type(prcp_folder).__name__!r}"
        )
    prcp_folder = Path(prcp_folder)
    n_jobs = (
        n_workers
        if n_workers is not None
        else int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    )
    n_jobs = max(1, min(n_jobs, len(run_ids)))
    logger.info(f"Processing {len(run_ids)} runs with {n_jobs} workers.")

    raw_results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_single_station_lparam)(run_id, prcp_folder, delta_t)
        for run_id in run_ids
    )

    results = [r for _, r in raw_results if r is not None]
    failed_ids = [rid for rid, r in raw_results if r is None]

    if failed_ids:
        logger.warning(f"{len(failed_ids)}/{len(run_ids)} run(s) failed: {failed_ids}")

    return results
