"""
03_SL_select_runs.py
-----------------------------
Identify and save valid 30-minute near-neutral (slightly unstable) runs from the CPER NEON dataset

Pipeline
--------

1. Load pre-selected 30-minutes runs.
2. Apply local despiking (threshold = 5σ).
3. Rotate wind vector to mean-flow FoR.
4. Check stationarity via the SF₂ and RVS plateau criteria
5. Compute bulk turbulence statistics (ustar, fluxes, stability).
6. Save timestamps of valid near-neutral (slightly unstable) stationary runs.
"""

# %%
from __future__ import annotations

from pathlib import Path
import shutil
import logging
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from time_irrev.preprocessing import despike
from time_irrev.config import OUTPUT_DIR
from time_irrev.mplstyle import apply_style

from functools import partial
from time_irrev.turbulence import process_all_runs
from time_irrev.preprocessing import load_neon_run, rotate_to_mean_flow_hpf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

apply_style()
np.random.seed(0)  # For reproducibility of T permutation

# %%
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUN_DIR = Path(f"./data/neon/runs20hz_highpass_all/")

RUN_LIST_OUT = OUTPUT_DIR / "CPER_runs_summary.txt"
RUN_SAVEDIR = Path("./data/turbulence/CPER_30min_processed/")
shutil.rmtree(RUN_SAVEDIR, ignore_errors=True)
RUN_SAVEDIR.mkdir(parents=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SITE = "CPER"
STAT_THRESH = 0.1  # SF₂ and RVs stationarity tolerance, see check_stationarity for more details
MESOSCALE_CUTOFF = 1 / (5 * 60)  # 5-min high-pass cutoff [Hz]

N_STAT_SUBWIN = (
    6  # Number of equal sub-windows for stationary test (Foken & Wichura, 1996)
)

Z_REF = 8.71
DELTA_T = 1/20 
THRESH_STAT = 0.1  # Maximum acceptable fractional drift of SF₂ over the plateau window, dimensionless and analogous to the RVS ratio

if __name__ == "__main__":
    # %%
    # ---------------------------------------------------------------------------
    # Load pre-selected runs
    # ---------------------------------------------------------------------------

    manifs = []
    for y in range(2016, 2025):
        try:
            m = pd.read_csv(f"./data/neon/runs20hz_highpass_all_metadata/{SITE}/{y}/{SITE}_{y}_manifest.csv")
        except:
            continue
        manifs.append(m)

    manifest = pd.concat(manifs, ignore_index=True, axis=0)
    valid = manifest[(manifest["hp_status"] == "filtered") & (manifest["valid_fraction"] >= 0.99)]
    RUNS = valid["run_id"].values

    # %%
    # ---------------------------------------------------------------------------
    # Pre-processing, stationarity and turbulent flux calculation
    # ---------------------------------------------------------------------------
    preprocessing = [
        partial(
            despike,
            cols=["u", "v", "w", "T", "q"],
            threshold=5,
            method="global",
            interp_method="linear",
        ),
        partial(
            rotate_to_mean_flow_hpf,
            u_key="u", 
            v_key="v"
        ),
    ]

    cleaned_segments, run_summary = process_all_runs(
        RUNS,
        partial(
            load_neon_run,
            dir=RUN_DIR,
        ),
        z_eff=Z_REF,
        delta_t=DELTA_T,
        preprocessing=preprocessing,
        rho_mean=1.2922,
        stationarity_params={
            "cols": ["ur", "w", "T", "q"],
            "n_subwindows": N_STAT_SUBWIN,
            "upper_tau": 1 / MESOSCALE_CUTOFF,
            # "int_scale_multiplier": 15,
        },
    )

    # ---------------------------------------------------------------------------
    # Save valid runs
    # ---------------------------------------------------------------------------
    # %%
    # ---- Select near-neutral stationary runs --------------------------------
    run_summary[f"sf2fd_ok"] = (run_summary[[f"sf2fd_{var}" for var in ["ur", "w", "T"]]] < THRESH_STAT).all(axis=1)
    run_summary[f"rvs_ok"] = (run_summary[[f"rvs_{var}" for var in ["ur", "w", "T"]]] < THRESH_STAT).all(axis=1)

    # logger.info(
    #     f'{len(run_summary[run_summary["stab"].abs() < 0.1])} / {len(run_summary)} runs satisfying |stab| < 0.1'
    #     f'and {run_summary["sf2fd_ok"].sum()} / {len(run_summary["sf2fd_ok"])} runs satisfying SF2FD < {THRESH_STAT}' 
    #     f'and {run_summary["rvs_ok"].sum()} / {len(run_summary["rvs_ok"])} runs satisfying RVS < {THRESH_STAT}'
    # )

    # %%
    valid = run_summary.query(
        "stab > -0.1 and stab < 0 and sf2fd_ok and rvs_ok"
    ).drop(columns="run_id")
    logger.info(
        f"Valid stationary near-neutral (slightly unstable) runs: {len(valid)} / {len(run_summary)}"
    )

    # %%
    # ---- Save valid segments -----------------------------------------------
    valid_segments = [cleaned_segments[i] for i in valid.index]
    for i, seg in enumerate(valid_segments):
        seg.to_parquet(RUN_SAVEDIR / f"run_{i}.parquet")
    logger.info(f"{len(valid_segments)} valid segments saved to: {RUN_SAVEDIR}")

    valid = valid.reset_index(drop=True)
    valid.index.name = "run_id"
    valid.to_csv(RUN_LIST_OUT, sep="\t")
    logger.info(f"Run list saved to: {RUN_LIST_OUT}")