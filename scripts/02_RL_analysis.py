"""
03_roughness_layer_analysis.py
-------------------------------
Irreversibility analysis for the Duke Forest roughness-layer dataset
(Katul et al., PoF 2008).

Pipeline
--------
1. Load pre-selected 30-min near-neutral runs (from ``01_select_runs.py``).
2. Despike each run (global threshold, σ = 5).
3. Normalise each variable to zero-mean, unit-variance.
4. Compute ACF and integral scale.
5. Compute irreversibility metrics for ur, w, T, Q_corr.
6. Repeat on a randomly permuted copy of T to establish a reversible reference.
7. Plot and save ensemble figure.

Output
------
``output/time_reversibility/RL_irrev.pdf``
"""

# %%
from __future__ import annotations

from pathlib import Path
import logging

import numpy as np
import pandas as pd

from time_irrev.config import DELTA_T_RL, OUTPUT_DIR
from time_irrev.irreversibility import irreversibility_analysis
from time_irrev.plotting import plot_irreversibility_multiscale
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
RUN_LIST_FILE = OUTPUT_DIR / "RL_runs_summary.txt"
RUN_SAVEDIR = Path("./data/turbulence/RL_30min_processed/")

ANALYSIS_VARS = ["ur", "w", "T", "Q_corr"]


# %%
# ---------------------------------------------------------------------------
# Run loader
# ---------------------------------------------------------------------------
def load_run(run_id: str) -> pd.DataFrame:
    """
    Load a single run's data from the processed directory.

    Expects files named like "run_0001.csv", "run_0002.csv", etc.
    """
    fname = RUN_SAVEDIR / f"run_{run_id}.parquet"
    if not fname.exists():
        raise FileNotFoundError(f"Run file {fname} not found.")
    return pd.read_parquet(fname)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# %%
if __name__ == "__main__":
    #  %%
    logger.info(f"Loading run list from: {RUN_LIST_FILE}")

    if not RUN_LIST_FILE.exists():
        raise FileNotFoundError(
            f"{RUN_LIST_FILE} not found.  Run 01_select_runs.py first."
        )

    summary = pd.read_csv(RUN_LIST_FILE, sep="\t", index_col="run_id")
    results = irreversibility_analysis(
        run_ids=list(summary.index),
        delta_t=DELTA_T_RL,
        analysis_vars=ANALYSIS_VARS,
        load_run=load_run,
    )
    logger.info("Analysis complete.")

    # %%
    fig, _ = plot_irreversibility_multiscale(
        results,
        delta_t=DELTA_T_RL,
        var_list=ANALYSIS_VARS + ["T_perm"],
        metrics=["skewness", "rev_coeff", "kl_div", "hellinger"],
        scale_range=(0.05, 10),
        ncols=2,
        band="ci",
        # figsize=(10, 4),
        fname="RL_irrev",
    )
