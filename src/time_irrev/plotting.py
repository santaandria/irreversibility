"""
plotting.py
-----------
Reusable figure utilities for time-irreversibility publications.

All functions accept pre-computed result dictionaries and return
Matplotlib Figure/Axes objects so callers retain full control.

Functions
---------
plot_irreversibility_multiscale : single-dataset multi-metric 2x2 figure.
plot_ensemble_comparison        : two-group ensemble comparison figure.
plot_resampled_timeseries       : quick visualisation of raw high-frequency data.
compute_ensemble_stats          : helper - mean, CI, SE across a station group.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any
import string

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from .config import COLORS, OUTPUT_DIR
from .io import load_results

# ---------------------------------------------------------------------------
# Metric label registry  (LaTeX)
# ---------------------------------------------------------------------------

METRIC_LABELS: dict[str, str] = {
    "rev_coeff": r"$R_{\tau}$",
    "skewness": r"$\langle \left ( \Delta_{\tau} X \right)^{3} \rangle$",
    "hellinger": r"$H_{\tau}$",
    "kl_div": r"$\langle Z_{\tau} \rangle$",
    "asym_muller": r"$A_{\tau}$",
}


# ---------------------------------------------------------------------------
# Ensemble statistics helper
# ---------------------------------------------------------------------------


def compute_ensemble_stats(
    scale_interp: np.ndarray,
    station_ids: list[str],
    metric: str,
    results_dir: Path | str = OUTPUT_DIR,
    fname_template: str = "{station_id}_results.json",
) -> dict[str, np.ndarray] | None:
    """
    Interpolate per-station results onto a common scale grid and return
    ensemble statistics.

    Parameters
    ----------
    scale_interp : ndarray
        Target normalised lag grid (τ/Γ₀).
    station_ids : list of str
        Station identifiers.
    metric : str
        Key in the result dictionary (e.g. ``"skewness"``).
    results_dir : path-like
    fname_template : str

    Returns
    -------
    dict with keys ``mean``, ``ci_lower``, ``ci_upper``, ``std_error``,
    or None if no stations could be loaded.
    """
    ensemble: list[np.ndarray] = []

    for sid in station_ids:
        try:
            res = load_results(results_dir, sid, fname_template)
        except FileNotFoundError:
            continue

        scales = res["scales"]
        values = res[metric]
        mask = ~np.isnan(values)

        if mask.sum() < 2:
            continue

        try:
            f = interp1d(scales[mask], values[mask], kind="linear", bounds_error=True)
            ensemble.append(f(scale_interp))
        except ValueError as exc:
            warnings.warn(f"Interpolation failed for {sid}: {exc}", stacklevel=2)

    if not ensemble:
        return None

    arr = np.array(ensemble)
    n = np.maximum(np.sum(~np.isnan(arr), axis=0), 1)
    return {
        "mean": np.nanmean(arr, axis=0),
        "ci_lower": np.nanpercentile(arr, 2.5, axis=0),
        "ci_upper": np.nanpercentile(arr, 97.5, axis=0),
        "std_error": np.nanstd(arr, axis=0) / np.sqrt(n),
    }


# ---------------------------------------------------------------------------
# Multi-metric irreversibility panel
# ---------------------------------------------------------------------------


def _interp_to_grid(x, y, x_new, log_x=True):
    """Linear interpolation (in log-x by default); NaN outside the data range."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if log_x:
        ok &= x > 0
    x, y = x[ok], y[ok]
    if x.size < 2:
        return np.full(np.shape(x_new), np.nan)
    x, idx = np.unique(x, return_index=True)  # sorts and drops duplicate x
    y = y[idx]
    xq = np.asarray(x_new, float)
    if log_x:
        x, xq = np.log(x), np.log(xq)
    return np.interp(xq, x, y, left=np.nan, right=np.nan)


# %%
def _collect_ensemble_data(
    results: list[dict[str, dict[str, np.ndarray | float]]],
    delta_t: float,
    metrics: list[str],
    scale_interp: np.ndarray,
    var_list: list[str] | None = None,
    stations_group: dict[str, str] | None = None,
) -> dict[str, dict[str, list[np.ndarray]]]:
    """
    Interpolate every (run, variable, metric) onto `scale_interp`.
    If results contains the precipitation analysis results, the station group is
     used to separate the PRCP from different clusters.

    Returns
    -------
    data : dict
        ``data[metric][var]`` is a list of 1D arrays (one per run), each
        already interpolated onto `scale_interp`.
    """
    precip = False
    if stations_group is not None:
        precip = True
        var_list = ["PRCP", "PRCP_perm"]

    data: dict[str, dict[str, list[np.ndarray]]] = {
        metric: {
            var: [] for var in (var_list if not precip else ["HE", "LE", "PRCP_perm"])
        }
        for metric in metrics
    }

    for i, run_results in enumerate(results):
        for var in var_list:
            run_data = run_results.get(var)
            if run_data is None:
                warnings.warn(f"Run {i}: variable '{var}' missing, skipped.")
                continue

            scales = run_data.get("scales")
            int_scale = run_data.get("int_scale")
            if (
                scales is None
                or int_scale is None
                or not np.isfinite(int_scale)
                or int_scale == 0
            ):
                warnings.warn(
                    f"Run {i} ({var}): missing/invalid 'scales' or "
                    "'int_scale', skipped."
                )
                continue

            tau_norm = np.asarray(scales) * delta_t / int_scale

            for metric in metrics:
                values = run_data.get(metric)
                if values is None:
                    continue
                try:
                    interp_vals = _interp_to_grid(tau_norm, values, scale_interp)
                except Exception as e:
                    warnings.warn(
                        f"Interpolation failed for run {i} "
                        f"({var}, metric '{metric}'): {e}"
                    )
                    continue
                data[metric][
                    stations_group[run_results["run_id"]] if var == "PRCP" else var
                ].append(interp_vals)
    return data


def _plot_metric_panel(
    ax: plt.Axes,
    metric: str,
    data: dict[str, list[np.ndarray]],
    var_list: list[str],
    colors: list,
    scale_interp: np.ndarray,
    *,
    title: str,
    band: str = "std",
    ci: tuple[float, float] = (2.5, 97.5),
    min_runs: int = 3,
    show_as_ensemble: bool = True,
    log_scale: bool,
) -> None:
    """
    Draw the ensemble mean +/- band of one metric for every variable on `ax`.

    Parameters
    ----------
    band : {"std", "ci", "mean_ci"}
        "std"     : mean +/- one sample standard deviation across runs.
        "ci"      : empirical percentile interval across runs (see `ci`).
        "mean_ci" : t-based confidence interval on the mean; the level is
                    taken from `ci`, e.g. (2.5, 97.5) -> 95 %.
    min_runs : int
        Scales where fewer runs contribute are left blank (NaN).
    """
    if band not in ("std", "ci", "mean_ci"):
        raise ValueError(f"band must be 'std', 'ci' or 'mean_ci', got {band!r}")

    for var, color in zip(var_list, colors):
        runs = data[var]
        if not runs:
            warnings.warn(f"No valid runs for metric '{metric}', variable '{var}'.")
            continue

        if show_as_ensemble:
            ens_arr = np.stack(runs, axis=0)
            n = np.isfinite(ens_arr).sum(axis=0)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(ens_arr, axis=0)
                if band == "std":
                    std = np.nanstd(ens_arr, axis=0, ddof=1)
                    lower, upper = mean - std, mean + std
                elif band == "ci":
                    lower = np.nanpercentile(ens_arr, ci[0], axis=0)
                    upper = np.nanpercentile(ens_arr, ci[1], axis=0)
                else:  # "mean_ci"
                    level = (ci[1] - ci[0]) / 100
                    std = np.nanstd(ens_arr, axis=0, ddof=1)
                    tcrit = stats.t.ppf(0.5 + level / 2, np.maximum(n - 1, 1))
                    half = tcrit * std / np.sqrt(np.maximum(n, 1))
                    lower, upper = mean - half, mean + half

            bad = n < min_runs
            mean, lower, upper = (np.where(bad, np.nan, a) for a in (mean, lower, upper))

            ax.fill_between(scale_interp, lower, upper, color=color, alpha=0.2, lw=0)
            ax.plot(scale_interp, mean, "--", lw=2, c=color, label=var)

        else:
            for i, station_values in enumerate(runs):
                ax.plot(
                    scale_interp,
                    station_values,
                    "-",
                    lw=0.9,
                    alpha=0.45,
                    c=color,
                    label=var if i == 0 else "_nolegend_",
                )

    ax.axvline(x=1.0, ls="--", lw=0.5, c="k")
    ax.set_xlabel(r"$\tau / \Gamma_o$")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_xscale("log")
    ax.set_title(title, loc="left")
    if log_scale:
        ax.set_yscale("log")


def plot_irreversibility_multiscale(
    results: list[dict[str, dict[str, np.ndarray | float]]],
    delta_t: float,
    metrics: list[str] | None = None,
    *,
    scale_range: tuple[float, float] = (0.05, 10.1),
    n_interp: int = 200,
    show_as_ensemble: bool = True,
    band: str = "std",
    ci: tuple[float, float] = (2.5, 97.5),
    min_runs: int = 3,
    log_metrics: tuple[str, ...] = ("kl_div",),
    ncols: int = 2,
    var_list: list[str] | None = None,
    stations_group: dict[str, str] | None = None,
    diag_var: str | None = None,
    figsize: tuple[float, float] | None = None,
    fname: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Grid of irreversibility metrics against normalised lag tau / Gamma_0.

    For each metric, overlays the ensemble mean (+/- std across runs) of every
    variable in `var_list`, after interpolating each run onto a common
    log-spaced grid of normalised lag.

    Parameters
    ----------
    ...
    diag_var : str or None
        If given, plot only this diagnostic variable: the ensemble summary
        from `_plot_metric_panel`, plus every individual run as a thin grey
        line. Overrides `var_list` and `stations_group`.
    ...
    """
    precip = False
    if metrics is None:
        metrics = ["skewness", "rev_coeff", "kl_div", "hellinger"]

    if diag_var is not None:
        var_list = [diag_var]
    elif var_list is None:
        if stations_group is not None:
            precip = True
            var_list = ["HE", "LE", "PRCP_perm"]
        else:
            raise ValueError(
                "One of diag_var, stations_group or var_list must be provided."
            )

    scale_interp = np.logspace(
        np.log10(scale_range[0]), np.log10(scale_range[1]), n_interp
    )

    data = _collect_ensemble_data(
        results,
        delta_t,
        metrics,
        scale_interp,
        var_list=var_list if not precip else None,
        stations_group=stations_group if diag_var is None else None,
    )

    n_panels = len(metrics)
    nrows = int(np.ceil(n_panels / ncols))
    if figsize is None:
        figsize = (3.5 * ncols, 3.0 * nrows)

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axs = axs.flatten()

    colors = list(COLORS)
    panel_labels = [f"({c})" for c in string.ascii_lowercase[:n_panels]]

    for ax, metric, label in zip(axs, metrics, panel_labels):
        _plot_metric_panel(
            ax,
            metric,
            data[metric],
            var_list,
            colors,
            scale_interp,
            title=label,
            log_scale=metric in log_metrics,
            band=band,
            ci=ci,
            min_runs=min_runs,
            show_as_ensemble=show_as_ensemble,
        )

        if diag_var is not None:
            first = True
            for r in results:
                if diag_var not in r or metric not in r[diag_var]:
                    continue
                res = r[diag_var]
                tau_norm = res["scales"] * delta_t / res["int_scale"]
                mask = (tau_norm >= scale_range[0]) & (tau_norm <= scale_range[1])
                ax.plot(
                    tau_norm[mask],
                    np.asarray(res[metric])[mask],
                    c="gray",
                    linestyle="-",
                    alpha=0.5,
                    lw=0.5,
                    zorder=1,
                    label="Individual runs" if first else "_nolegend_",
                )
                first = False

    for ax in axs[n_panels:]:
        ax.set_visible(False)

    handles, labels = axs[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(len(handles), 5),
            frameon=True,
            bbox_to_anchor=(0.5, 0.98),
        )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    if fname is not None:
        fig.savefig(OUTPUT_DIR / f"{fname}.pdf", format="pdf")

    return fig, axs


# ---------------------------------------------------------------------------
# Ensemble comparison (two station groups)
# ---------------------------------------------------------------------------


def plot_ensemble_comparison(
    station_groups: list[Any],
    group_labels: list[str],
    metrics: list[str],
    results_dir: Path | str = OUTPUT_DIR,
    fname_template: str = "{station_id}_results.json",
    perm_template: str = "{station_id}_perm_results.json",
    show_uncertainty: str = "ci",
    fname: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Compare irreversibility metrics across two station groups with permuted
    (reversible) reference bands.

    Parameters
    ----------
    station_groups : list of DataFrame
        Each DataFrame must have a ``station_id`` column.
    group_labels : list of str
        Display names for the legend.
    metrics : list of str
        Metrics to plot (one sub-plot per metric).
    results_dir : path-like
    fname_template, perm_template : str
        Filename templates for data and permuted results respectively.
    show_uncertainty : {"ci", "se", None}
    fname : str or None
        If given, saves figure to OUTPUT_DIR.

    Returns
    -------
    fig, axs
    """
    scale_interp = np.logspace(-2, np.log10(19.9), 100)
    n_metrics = len(metrics)
    ncols = min(n_metrics, 2)
    nrows = (n_metrics + 1) // 2

    fig, axs = plt.subplots(nrows, ncols, figsize=(7, 3 * nrows), tight_layout=True)
    axs = np.asarray(axs).flatten()

    for ax, metric in zip(axs, metrics):
        ylabel = METRIC_LABELS.get(metric, metric)

        for i, (grp_df, glabel) in enumerate(zip(station_groups, group_labels)):
            sids = grp_df["station_id"].tolist()

            stats_data = compute_ensemble_stats(
                scale_interp, sids, metric, results_dir, fname_template
            )
            stats_perm = compute_ensemble_stats(
                scale_interp, sids, metric, results_dir, perm_template
            )

            if stats_data is None:
                continue

            ax.plot(
                scale_interp, stats_data["mean"], "--", lw=2, c=COLORS[i], label=glabel
            )

            lo = (
                stats_data["ci_lower"]
                if show_uncertainty == "ci"
                else stats_data["mean"] - stats_data["std_error"]
            )
            hi = (
                stats_data["ci_upper"]
                if show_uncertainty == "ci"
                else stats_data["mean"] + stats_data["std_error"]
            )
            ax.fill_between(scale_interp, lo, hi, color=COLORS[i], alpha=0.2, lw=0)

            if stats_perm is not None:
                plo = (
                    stats_perm["ci_lower"]
                    if show_uncertainty == "ci"
                    else stats_perm["mean"] - stats_perm["std_error"]
                )
                phi = (
                    stats_perm["ci_upper"]
                    if show_uncertainty == "ci"
                    else stats_perm["mean"] + stats_perm["std_error"]
                )
                ax.fill_between(
                    scale_interp, plo, phi, color=COLORS[2], alpha=0.7, lw=0
                )

        ax.axvline(x=1.0, ls="--", lw=0.5, c="k")
        ax.set_xlabel(r"$	au / \Gamma_{o}$")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        if metric in ("kl_div",):
            ax.set_yscale("log")
        ax.legend()

    if fname is not None:
        fig.savefig(OUTPUT_DIR / f"{fname}.pdf", dpi=300, format="pdf")

    return fig, axs


# ---------------------------------------------------------------------------
# Raw time series visualisation
# ---------------------------------------------------------------------------


def plot_resampled_timeseries(
    df: pd.DataFrame,
    variables: list[str],
    ylabels: dict[str, str],
    colors: list[str] | None = None,
    resampling: str = "1min",
    ref: str | None = None,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Resample and display a multi-variable high-frequency record.
    Parameters
    ----------
    df : pd.DataFrame
        High-frequency record with ``DatetimeIndex``.
    variables : list of str
        Columns to plot (one panel each).
    ylabels : dict
        Mapping variable → y-axis label string.
    colors : list of str or None
        One colour per variable; defaults to project palette.
    resampling : str
        Pandas offset alias for visual resampling (e.g. ``"1min"``).
    ref : tuple or None
        Optional time slice(e.g. ``("2006-04-28", "2006-05-04")``)
        indicating a reference period to highlight with a grey shaded area.
    Returns
    -------
    fig, axs
    """
    colors = colors or COLORS
    resampled = df.resample(resampling).mean()
    time_span = resampled.index[-1] - resampled.index[0]
    fig, axs_arr = plt.subplots(
        len(variables), 1, figsize=(9, len(variables) * 1.5), tight_layout=True
    )
    axs = [axs_arr] if len(variables) == 1 else list(axs_arr)
    for ax, var, color in zip(axs, variables, colors):
        ax.plot(resampled[var], c=color, ls="-", lw=0.5)
        ax.set_ylabel(ylabels.get(var, var))

    # Parse and apply the reference shading
    if ref is not None:
        for ax in axs:
            ax.axvspan(
                pd.Timestamp(ref[0]),
                pd.Timestamp(ref[1]),
                color="grey",
                alpha=0.2,
                zorder=0,
            )

    for ax in axs:
        ax.set_xlim(axs[0].get_xlim())
        if time_span < pd.Timedelta(days=3):
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
        else:
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    return fig, axs


# ---------------------------------------------------------------------------
# Integral scale map
# ---------------------------------------------------------------------------

def plot_integral_scale_map(veneto_map_inset, lparams, station_group_masks, save_dir):
    """Plot integral scale map."""
    veneto_map_inset.add_scatter(
        data_df=lparams,
        data_col="int_scale",
        crs=4326,
        temporary=True,
        to_show=["raster", "base"],
        x_col="Lon",
        y_col="Lat",
        s=100,
        cmap="plasma",
        cb_label="$\\Gamma_{{o}} [h]$",
        categories=station_group_masks,
        save_filepath=save_dir / "integral_scale_map.png",
    )