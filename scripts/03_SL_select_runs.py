"""
03_SL_select_runs.py
-----------------------------
Identify and save valid 30-minute near-neutral runs from the grass-site surface-layer dataset
(Zorzetto et al., PRF 2018).

Pipeline
--------

1. Load runs from the ASCII file list.
2. Reindex to a uniform 56 Hz grid (fill gaps with NaN).
3. Apply local despiking (threshold = 5σ).
4. Rotate wind vector to mean-flow frame.
5. High-pass filter to remove mesoscale modulation (cutoff: ?min).
6. Check stationarity via the SF₂ plateau and Foken & Wichura (1996) criteria.
7. Compute bulk turbulence statistics (ustar, fluxes, stability).
8. Save timestamps of valid near-neutral runs to disk.
"""

# %%
from __future__ import annotations

from pathlib import Path
import shutil
import logging
from functools import partial

import numpy as np
import pandas as pd

from src.time_irrev.config import Z_REF_SL
from src.time_irrev.turbulence import process_all_runs
from src.time_irrev.preprocessing import despike, rotate_to_mean_flow, apply_high_pass
from time_irrev.config import DELTA_T_SL, OUTPUT_DIR, COLORS
from time_irrev.mplstyle import apply_style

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
DATA_DIR = Path("./data/turbulence/Grass_Data/")
RUN_LIST_OUT = OUTPUT_DIR / "SL_runs_summary.txt"

RUN_SAVEDIR = Path("./data/turbulence/SL_30min_processed/")
shutil.rmtree(RUN_SAVEDIR, ignore_errors=True)
RUN_SAVEDIR.mkdir(parents=True)

FNAME_LIST = DATA_DIR / "list_names.txt"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STABILITY_THRESH = 0.1  # |ζ| ≤ STABILITY_THRESH → near-neutral
STAT_THRESH = 0.2  # SF₂ stationarity tolerance, see check_stationarity for more details
MESOSCALE_CUTOFF = 1 / (5 * 60)  # 5-min high-pass cutoff [Hz]
EC_COLS = ["ur", "vr", "w", "T"]
N_STAT_SUBWIN = (
    4  # Number of equal sub-windows for stationary test (Foken & Wichura, 1996)
)
THRESH_RVS = 0.3  # RVS acceptance threshold.  Foken & Wichura (1996) define RVS < 0.30 for stationarity
THRESH_SF2FD = 0.3  # Maximum acceptable fractional drift of SF₂ over the plateau window, dimensionless and analogous to the RVS ratio

# %%
# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------


def load_raw_data(fname) -> pd.DataFrame:
    """Load and concatenate all raw CSV files from *raw_dir*."""
    c = np.loadtxt(DATA_DIR / fname)
    return pd.DataFrame({"u": c[:, 0], "v": c[:, 1], "w": c[:, 2], "T": c[:, 3]})


preprocessing = [
    partial(
        despike,
        cols=["u", "v", "w", "T"],
        threshold=5,
        method="global",
        interp_method="linear",
    ),
    rotate_to_mean_flow,
    partial(
        apply_high_pass,
        cols=EC_COLS,
        dt=DELTA_T_SL,
        cutoff_freq=MESOSCALE_CUTOFF,
        keep=["T"],
    ),
]

# %%
if __name__ == "__main__":
    # %%
    with open(FNAME_LIST) as fh:
        fnames = fh.read().splitlines()

    cleaned_segments, run_summary = process_all_runs(
        fnames,
        load_raw_data,
        z_eff=Z_REF_SL,
        delta_t=DELTA_T_SL,
        preprocessing=preprocessing,
        rho_mean=1.2922,
        T_raw="T_raw",
        wind_cols=("u", "v"),
        stationarity_params={
            "cols": EC_COLS,
            "n_subwindows": N_STAT_SUBWIN,
            "upper_tau": 1 / MESOSCALE_CUTOFF,
            # "int_scale_multiplier": 15,
        },
    )

    # %%
    # ---- Select near-neutral stationary runs --------------------------------
    for metric, thresh in zip(["rvs", "sf2fd"], [THRESH_RVS, THRESH_SF2FD]):
        cols_stat = [f"{metric}_{var}" for var in ["ur", "w", "T"]]
        run_summary[f"{metric}_ok"] = (run_summary[cols_stat] < thresh).all(axis=1)
    logger.info(
        f'{len(run_summary[run_summary["rvs_ok"] & run_summary["sf2fd_ok"]])} runs satisfying RVS  < {THRESH_RVS} and SF2FD < {THRESH_SF2FD}'
    )

    valid = run_summary.query(
        f"abs(stab) <= {STABILITY_THRESH} and rvs_ok and sf2fd_ok"
    ).rename(columns={"run_id": "fname"})
    logger.info(
        f"Valid stationary near-neutral runs: {len(valid)} / {len(run_summary)}"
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

# %%
