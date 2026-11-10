"""
01_CPER_analysis.py
-------------------------------
Irreversibility analysis for the near-neutral (slightly unstable) runs from the CPER NEON dataset

Pipeline
--------
1. Load pre-selected 30-min near-neutral (slightly unstable) runs (from ``01_CPER_select_runs.py``).
2. Normalise each variable to zero-mean, unit-variance.
3. Compute ACF and integral scale.
4. Compute irreversibility metrics for ur, w, T, q.
5. Repeat on a randomly permuted copy of T to establish a reversible reference.
6. Plot and save ensemble figure.

Output
------
``output/time_reversibility/CPER_irrev.pdf``
"""
# %%
from __future__ import annotations

from pathlib import Path

import logging
import numpy as np
import pandas as pd

from time_irrev.irreversibility import irreversibility_analysis
from time_irrev.plotting import plot_irreversibility_multiscale
from time_irrev.mplstyle import apply_style

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/time_reversibility")
DELTA_T = 1/20

apply_style()
np.random.seed(0)  # For reproducibility of T permutation

# %%
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUN_LIST_FILE = OUTPUT_DIR / "CPER_runs_summary.txt"
RUN_SAVEDIR = Path("./data/turbulence/CPER_30min_processed/")

ANALYSIS_VARS = ["ur", "w", "T", "q"]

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
    # %%
    logger.info(f"Loading run list from: {RUN_LIST_FILE}")

    if not RUN_LIST_FILE.exists():
        raise FileNotFoundError(
            f"{RUN_LIST_FILE} not found.  Run 01_select_runs.py first."
        )

    summary = pd.read_csv(RUN_LIST_FILE, sep="\t", index_col="run_id")
    results = irreversibility_analysis(
        run_ids=list(summary.index),
        delta_t=DELTA_T,
        analysis_vars=ANALYSIS_VARS,
        load_run=load_run,
        log_grid=True
    )
    logger.info("Analysis complete.")

    # %% (Ensemble mean diagnostic)
    fig, _ = plot_irreversibility_multiscale(
        results,
        delta_t=DELTA_T,
        diag_var="w",
        metrics=["skewness", "rev_coeff", "kl_div", "hellinger"],
        scale_range=(1e-2, 1e2),
        ncols=2,
        band="ci",
        min_runs=20,
        show_as_ensemble=True,
        # figsize=(10, 4),
        fname="CPER_irrev_w_diag",
    )

    # %%
    fig, _ = plot_irreversibility_multiscale(
    results,
    delta_t=DELTA_T,
    var_list=ANALYSIS_VARS + ["T_perm"],
    metrics=["skewness", "rev_coeff", "kl_div", "hellinger"],
    scale_range=(1e-2, 1e2),
    ncols=2,
    band="ci",
    min_runs=20,
    show_as_ensemble=True,
    # figsize=(10, 4),
    fname="CPER_irrev",
    )