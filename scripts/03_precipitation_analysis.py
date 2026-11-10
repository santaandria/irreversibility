"""
04_precipitation_analysis.py
-----------------------------
Irreversibility analysis for ARPAV 5-minute precipitation data
(Veneto region, Italy).

Pipeline
--------
1. Load station metadata and integral-scale parameters.
2. For each station (parallelised with joblib):
   a. Read precipitation time series.
   b. Normalise to zero-mean, unit-variance.
   c. Compute irreversibility metrics using the modified (intermittent) estimators.
   d. Save result JSON.
3. Repeat with randomly permuted series (reversible reference).

Output
------
``output/time_reversibility/{station_id}_results.json``
``output/time_reversibility/{station_id}_perm_results.json``

Usage
-----
    python scripts/03_precipitation_analysis.py
"""

# %%
from __future__ import annotations

from pathlib import Path
import shutil
import logging

import numpy as np
import pandas as pd

from time_irrev.config import DELTA_T_PRCP, OUTPUT_DIR
from time_irrev.maps_helper import create_veneto_map
from time_irrev.plotting import plot_integral_scale_map
from time_irrev.precip import compute_lparams
from time_irrev.irreversibility import irreversibility_analysis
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
            int_scales=lparams["int_scale"].to_dict()
        )

        for station_id, result in zip(station_ids, results):
            if result is not None:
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
    fig, axs = plot_irreversibility_multiscale(
        results,
        delta_t=DELTA_T_PRCP,
        metrics=["skewness", "rev_coeff", "kl_div", "hellinger"],
        scale_range=(1e-2, 100),
        ncols=2,
        band="ci",
        stations_group=stations_group,
        # figsize=(10, 4),
        # fname="PRCP_irrev",
    )
    ymin, ymax = axs[2].get_ylim()
    axs[2].set_ylim((5e-7, ymax))
    leg = fig.legends[0]

    new_labels = {
        "HE": r"$\text{High Elevation}$",
        "LE": r"$\text{Low Elevation}$",
        "PRCP_perm": r"$\text{PRCP}_{\text{perm}}$",
    }
    for text in leg.get_texts():
        text.set_text(new_labels.get(text.get_text(), text.get_text()))
    fig.savefig(OUTPUT_DIR / "PRCP_irrev.pdf", format="pdf")
    logger.info("Plot generated")
# %%
