"""
03_precipitation_analysis.py
------------------------------------------
Irreversibility analysis for ARPAV 5-minute precipitation data
(Veneto region, Italy).

Pipeline
--------
1. Load station metadata and integral-scale parameters.
2. For each station (parallelised with joblib):
   a. Read precipitation time series.
   b. Identify dry intervals on the raw record, then normalise to zero mean
      and unit variance (inside the library).
   c. Compute irreversibility metrics using the modified (intermittent)
      estimators, on active pairs (zero-zero pairs excluded) and on all pairs.
   d. Save result JSON.
3. Repeat with randomly permuted series (reversible reference).
4. Plot:
   - the metrics on active pairs (zero-zero pairs excluded),
   - the same metrics on all pairs, with the same layout,
   - a 2 x 4 comparison of the two, ensemble-averaged by station group.

Output
------
``output/temp/precip_irrev/{station_id}_results.json``
``output/temp/PRCP_irrev_zero_pairs_excluded.pdf``
``output/temp/PRCP_irrev_all_pairs.pdf``
``output/temp/PRCP_irrev_zero_pairs_comparison.pdf``

Usage
-----
    python scripts/03_precipitation_analysis.py
"""

# %%
from __future__ import annotations

from pathlib import Path
import shutil
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from time_irrev.config import DELTA_T_PRCP, OUTPUT_DIR
from time_irrev.maps_helper import create_veneto_map
from time_irrev.plotting import plot_integral_scale_map
from time_irrev.precip import compute_lparams
from time_irrev.irreversibility_intermittent import irreversibility_analysis
from time_irrev.plotting import plot_irreversibility_multiscale
from time_irrev.io import save_results, load_results#
from time_irrev.mplstyle import apply_style


apply_style()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# %%data
# ---------------------------------------------------------------------------
# Paths and metadata
# ---------------------------------------------------------------------------
RUN_ANALYSIS = False  # If False, load previously saved results

DATA_DIR = Path("../data/filled_sampling")
META_CSV = Path("./data/gt_30y_lt_1perc_missing.csv")
OUTPUT_DIR = Path("./output/time_reversibility")

STATIONS_TO_REMOVE = ["096_RO_Ba", "112_RO_Ro"]

IRREV_SAVEDIR = OUTPUT_DIR / "precip_irrev/"
if RUN_ANALYSIS:
    shutil.rmtree(IRREV_SAVEDIR, ignore_errors=True)
    IRREV_SAVEDIR.mkdir(parents=True)


np.random.seed(0)  # reproducibility


# ---------------------------------------------------------------------------
# Plot settings and helpers
# ---------------------------------------------------------------------------
METRICS = ["skewness", "rev_coeff", "kl_div", "hellinger"]
VARS = ("PRCP", "PRCP_perm")
SCALE_RANGE = (2e-2, 30)
LEGEND_LABELS = {
    "HE": r"$\text{High Elevation}$",
    "LE": r"$\text{Low Elevation}$",
    "PRCP_perm": r"$\text{PRCP}_{\text{perm}}$",
}
GROUPS = ["HE", "LE", "PRCP_perm"]
# Approximate colours of the main precipitation figure; replace with the exact
# ones used in time_irrev.plotting if they differ.
GROUP_COLORS = {"HE": "#1f5aa6", "LE": "#ff3300", "PRCP_perm": "#22b14c"}


def all_pairs_view(results):
    """
    Copy of `results` in which the plain metric keys hold the all-pair values
    ("<metric>_all"), so that the same plotting function draws the version
    with zero-zero pairs included.
    """
    view = []
    for res in results:
        if res is None:
            view.append(None)
            continue
        new = dict(res)
        for var in VARS:
            if var not in res:
                continue
            d = dict(res[var])
            missing = [m + "_all" for m in METRICS if m + "_all" not in d]
            if missing:
                raise KeyError(
                    f"{res.get('run_id')}/{var} has no {missing}: rerun the analysis "
                    "with exclude_zero_pairs=True to get the all-pair metrics."
                )
            for m in METRICS:
                d[m] = d[m + "_all"]
            new[var] = d
        view.append(new)
    return view


def plot_main_figure(results, stations_group, savepath):
    """Precipitation figure in the layout of the main text, saved to `savepath`."""
    fig, axs = plot_irreversibility_multiscale(
        results,
        delta_t=DELTA_T_PRCP,
        metrics=METRICS,
        scale_range=SCALE_RANGE,
        ncols=2,
        band="ci",
        stations_group=stations_group,
        # figsize=(10, 4),
        # fname="PRCP_irrev",
    )
    ymin, ymax = axs[2].get_ylim()
    axs[2].set_ylim((5e-7, ymax))
    leg = fig.legends[0]
    for text in leg.get_texts():
        text.set_text(LEGEND_LABELS.get(text.get_text(), text.get_text()))
    fig.savefig(savepath, format="pdf")
    return fig, axs


def ensemble_by_group(results, stations_group, delta_t, grid, suffix="",
                      band="ci", min_frac=0.5):
    """
    Ensemble mean and band of each metric, by station group, on a common
    tau/Gamma_o grid.

    Each station's curve is interpolated (in log tau) onto `grid`, which is in
    units of tau/Gamma_o; it is NaN outside the lags computed for that station.
    Groups are the elevation groups of `stations_group` for "PRCP" and a single
    pooled group "PRCP_perm" for the permuted reference.

    suffix   : "" for active pairs (zero-zero excluded), "_all" for all pairs.
    band     : "std"  -> mean +/- 1 standard deviation across stations,
               "pct"  -> 2.5th-97.5th percentiles across stations.
    min_frac : a grid point is shown only where at least this fraction of the
               group's stations has a value, to avoid edge artefacts where a
               few stations alone set the mean.
    """
    curves: dict[str, dict[str, list]] = {}
    log_grid = np.log(grid)
    for res in results:
        if res is None:
            continue
        for var in VARS:
            if var not in res:
                continue
            group = "PRCP_perm" if var == "PRCP_perm" else stations_group[res["run_id"]]
            d = res[var]
            x = np.asarray(d["scales"], dtype=float) * delta_t / d["int_scale"]
            for m in METRICS:
                y = np.asarray(d[m + suffix], dtype=float)
                ok = np.isfinite(y) & (x > 0)
                yi = np.full_like(grid, np.nan)
                if ok.sum() >= 2:
                    yi = np.interp(log_grid, np.log(x[ok]), y[ok], left=np.nan, right=np.nan)
                curves.setdefault(group, {}).setdefault(m, []).append(yi)

    ens = {}
    for group, per_metric in curves.items():
        e = {"scales": grid}
        for m, arrs in per_metric.items():
            Y = np.vstack(arrs)
            n = np.sum(np.isfinite(Y), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
                mean = np.nanmean(Y, axis=0)
                sd = np.nanstd(Y, axis=0)
                if band == "std":
                    lo, hi = mean - sd, mean + sd
                elif band == "ci":
                    lo, hi = np.nanpercentile(Y, [2.5, 97.5], axis=0)
                else:
                    raise ValueError(f"Unknown band='{band}'")
            keep = n >= min_frac * Y.shape[0]
            for arr in (mean, lo, hi):
                arr[~keep] = np.nan
            e[m], e[m + "_lo"], e[m + "_hi"] = mean, lo, hi
        ens[group] = e
    return ens


def plot_zero_pairs_comparison(ens, keys, labels=None, colors=None, savepath=None,
                               scale_range=SCALE_RANGE):
    """2 x 4 comparison: top row with zero-zero pairs, bottom row without."""
    ylabels = [r"$\langle(\Delta_{\tau}X)^{3}\rangle$", r"$R_{\tau}$",
               r"$\langle Z_{\tau}\rangle$", r"$H_{\tau}$"]
    rows = [("with", "With zero-zero pairs"), ("without", "Without zero–zero pairs")]
    labels = labels or {}
    if colors is None:
        colors = plt.colormaps['magma'](np.linspace(0.1, 0.9, len(keys)))

    scale = 18 / 12
    rc = {
        'font.size': 14 * scale,
        'axes.titlesize': 16 * scale,
        'axes.labelsize': 16 * scale,
        'xtick.labelsize': 14 * scale,
        'ytick.labelsize': 14 * scale,
        'legend.fontsize': 12 * scale,
        'figure.titlesize': 20 * scale,
    }
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 4, figsize=(21, 11), sharex=True,
                                tight_layout=True)
        for r, (s, row_title) in enumerate(rows):
            for c, (m, ylab) in enumerate(zip(METRICS, ylabels)):
                ax = axs[r, c]
                for key, col in zip(keys, colors):
                    d = ens[s].get(key)
                    if d is None or m not in d:
                        continue
                    ax.plot(d["scales"], d[m], '--', lw=2, c=col,
                            label=labels.get(key, key))
                    ax.fill_between(d["scales"], d[m + "_lo"], d[m + "_hi"],
                                    color=col, alpha=0.2, lw=0)
                ax.axvline(x=1, linestyle="--", linewidth=0.5, c="k")
                ax.set_xscale("log")
                ax.set_xlim(scale_range)
                if m == "kl_div":
                    ax.set_yscale("log") 
                ax.set_ylabel(ylab)
                ax.set_title(f"({chr(97 + 4 * r + c)})")
                if r == 1:
                    ax.set_xlabel(r"$\tau / \Gamma_o$")
            axs[r, 0].annotate(row_title, xy=(0, 1.15), xycoords="axes fraction",
                               fontweight="bold")
        axs[0, 2].set_ylim(bottom=5e-7)  
        axs[1, 2].set_ylim(bottom=5e-7)  
        #axs[0, 0].legend(loc=2)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=min(len(handles), 5),
                frameon=True,
                bbox_to_anchor=(0.5, 0.98),
            )
        if savepath is not None:
            fig.savefig(savepath, dpi=300)
    plt.show()
    return fig, axs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# %%
if __name__ == "__main__":
    # %%
    stations_df = (
        pd.read_csv(META_CSV)
        .set_index("station_id")
        .drop(STATIONS_TO_REMOVE, errors="ignore")
        .reset_index()
    )
    station_ids = stations_df["station_id"].tolist()
    logger.info("Running integral computation")
    lp = compute_lparams(station_ids, DATA_DIR, DELTA_T_PRCP)
    lparams = pd.DataFrame(lp).set_index("station_id")
    lparams.to_csv(OUTPUT_DIR / "lparams.csv", index=True)
    lparams = lparams.join(stations_df.set_index("station_id")[["Elv", "Lat", "Lon"]])
    stations_group = lparams["Elv"].gt(250).map({True: "HE", False: "LE"}).to_dict()

    # %%
    lparams["int_scale"] = lparams["A"] / 4
    station_group_masks = {
        "d": stations_df["Elv"] > 250,
        "o": stations_df["Elv"] <= 250,
    }
    veneto_map_inset = create_veneto_map(cb=1.5, show=False, add_inset=True)
    plot_integral_scale_map(veneto_map_inset, lparams.reset_index(), station_group_masks, OUTPUT_DIR)
    logger.info("Integral scale map saved to output directory.")
    # %%

    if RUN_ANALYSIS:
        logger.info("Running irreversibility analysis for precipitation data.")
        results = irreversibility_analysis(
            run_ids=station_ids,
            delta_t=DELTA_T_PRCP,
            load_run=lambda station_id: pd.read_csv(
                DATA_DIR / f"{station_id}.csv",
                parse_dates=["datetime"],
                index_col="datetime",
            ),
            analysis_vars=["PRCP"],
            int_scales=lparams["int_scale"].to_dict(),
            exclude_zero_pairs = True,   # all-pair metrics as "<metric>_all"
            s3_active_pairs = True,
        )

        for result in results:
            station_id = result["run_id"]
            save_results(
                IRREV_SAVEDIR,
                result,
                station_id,
                fname_template="{station_id}_results.json",
            )
            logger.info(f"Results for {station_id} saved")

        logger.info("Analysis complete.")

    else:
        logger.info("Loading previously saved results.")
        results = []
        for station_id in station_ids:
            try:
                result = load_results(
                    IRREV_SAVEDIR,
                    station_id,
                    fname_template="{station_id}_results.json",
                )
                results.append(result)
            except FileNotFoundError:
                logger.warning(f"Results file not found for station {station_id}.")
                results.append(None)

    # %%
    logger.info(f"Generating the plots")
    
    plot_main_figure(results, stations_group,
                     OUTPUT_DIR / "PRCP_irrev_zero_pairs_excluded.pdf")
    plot_main_figure(all_pairs_view(results), stations_group,
                     OUTPUT_DIR / "PRCP_irrev_all_pairs.pdf")

    # %%
    grid = np.logspace(np.log10(SCALE_RANGE[0]), np.log10(SCALE_RANGE[1]), 200)
    ens = {
        "without": ensemble_by_group(results, stations_group, DELTA_T_PRCP, grid, suffix=""),
        "with": ensemble_by_group(results, stations_group, DELTA_T_PRCP, grid, suffix="_all"),
    }
    plot_zero_pairs_comparison(
        ens, GROUPS,
        labels=LEGEND_LABELS,
        colors=[GROUP_COLORS[g] for g in GROUPS],
        savepath=OUTPUT_DIR / "PRCP_irrev_zero_pairs_comparison.pdf",
    )
    logger.info("Plots generated")
# %%