"""
01_select_runs.py
-----------------
Identify and save valid 30-minute near-neutral runs from the Duke Forest
Hardwood tower high-frequency record.

Pipeline
--------
1. Load all raw CSV files and concatenate into a single DataFrame.
2. Reindex to a uniform 10 Hz grid (fill gaps with NaN).
3. Global despiking (threshold = 5σ).
4. Identify contamination threshold from reference period (3σ of high-pass filtered Q).
5. Flag segments with high contamination (|Q_filtered| > threshold).
6. Split into 30-min segments dropping those with NaNs or contamination flags.
7. Apply local despiking (threshold = 5σ).
8. Apply density corrections (WPL) to CO₂ and H₂O.
9. Rotate wind vector to mean-flow frame.
10. High-pass filter to remove mesoscale modulation (cutoff: 1/5min).
11. Check stationarity via the SF₂ plateau and Foken & Wichura (1996) criteria.
12. Compute bulk turbulence statistics (ustar, fluxes, stability).
13. Save timestamps of valid near-neutral runs to disk.
"""

# %%
from __future__ import annotations

import warnings
from pathlib import Path
import shutil
from functools import partial

import numpy as np
import pandas as pd
import logging

from time_irrev.utils import is_interactive
from time_irrev.config import (
    DELTA_T_RL,
    Z_REF,
    D,
    OUTPUT_DIR,
    COLORS,
)
from time_irrev.preprocessing import (
    reindex_to_uniform_grid,
    despike,
    density_corrections,
    rotate_to_mean_flow,
    high_pass_filter,
    apply_high_pass,
    flag_contamination_periods,
    split_into_valid_segments,
)
from time_irrev.turbulence import process_all_runs
from time_irrev.mplstyle import apply_style
from time_irrev.plotting import plot_resampled_timeseries

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")
apply_style()

# %%
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DATA_DIR = Path("./data/turbulence/Dukeforest_10Hz/Raw_Data/")
RUN_LIST_OUT = OUTPUT_DIR / "RL_runs_summary.txt"
RUN_SAVEDIR = Path("./data/turbulence/RL_30min_processed/")
shutil.rmtree(RUN_SAVEDIR, ignore_errors=True)
RUN_SAVEDIR.mkdir(parents=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STABILITY_THRESH = 0.1  # |ζ| ≤ STABILITY_THRESH → near-neutral
STAT_THRESH = 0.2  # SF₂ stationarity tolerance, see check_stationarity for more details
MESOSCALE_CUTOFF = 1 / (5 * 60)  # 5-min high-pass cutoff [Hz]

CONTAM_REF_PERIOD = ("2006-04-28", "2006-05-04")  # Clean reference window
CONTAM_SIGMA = 5.0  # Detection threshold [σ]
CONTAM_RM_WINDOW_H = 1  # Rolling-mean window for anomaly detection [hours]
CONTAM_LAG_H = (
    1  # Forward lag: flag runs within this window after a contamination event [hours]
)
CONTAM_HP_CUTOFF = 1 / 3600  # High-pass cutoff for Q filtering [Hz]

SEGMENT_DURATION = "30min"

EC_COLS = ["ur", "w", "T", "CO2_corr", "Q_corr"]
N_STAT_SUBWIN = (
    6  # Number of equal sub-windows for stationary test (Foken & Wichura, 1996)
)
THRESH_RVS = 0.3  # RVS acceptance threshold.  Foken & Wichura (1996) define RVS < 0.30 for stationarity
THRESH_SF2FD = 0.2  # Maximum acceptable fractional drift of SF₂ over the plateau window, dimensionless and analogous to the RVS ratio


# %%
# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------


def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    """Load and concatenate all raw CSV files from *raw_dir*."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    dfs = [pd.read_csv(f, index_col=0, parse_dates=True) for f in csv_files]
    df = pd.concat(dfs).sort_index()
    return df


preprocessing = [
    partial(
        despike,
        cols=["u", "v", "w", "T", "CO2", "Q"],
        window=None,
        threshold=5,
        method="global",
        interp_method="linear",
    ),
    density_corrections,
    rotate_to_mean_flow,
    partial(apply_high_pass, cols=EC_COLS, dt=DELTA_T_RL, cutoff_freq=MESOSCALE_CUTOFF),
]

# %%
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # %%
    logger.info("Loading raw data...")
    df = load_raw_data(RAW_DATA_DIR)
    logger.info("Loaded data...")
    df = reindex_to_uniform_grid(df, fsamp="100ms").replace(-6999, np.nan)
    df = despike(
        df, cols=["u", "v", "w", "T", "CO2", "Q", "P"], threshold=5, method="global"
    )

    fig, axs = plot_resampled_timeseries(
        df,
        variables=["u", "v", "w", "T", "CO2", "Q"],
        colors=[COLORS[0]] * 6,
        ylabels={
            "u": "$u$ [m/s]",
            "v": "$v$ [m/s]",
            "w": "$w$ [m/s]",
            "T": "$T$ [°C]",
            "CO2": "$CO_2$ [mg/m³]",
            "Q": "$Q$ [g/m³]",
        },
        resampling="1min",
        ref=CONTAM_REF_PERIOD,
    )

    # %%
    # ---- Calibrate contamination threshold from reference period -----------
    ref_q = df.loc[CONTAM_REF_PERIOD[0] : CONTAM_REF_PERIOD[1], "Q"].interpolate(
        method="linear", limit_direction="both"
    )
    q_filtered_ref = high_pass_filter(
        ref_q.values, DELTA_T_RL, cutoff_freq=CONTAM_HP_CUTOFF
    )
    contamination_thresh = CONTAM_SIGMA * q_filtered_ref.std()

    # Diagnostic plot
    if is_interactive():
        ref_plot = pd.DataFrame(
            {"Q": ref_q.values, "Q_filtered": q_filtered_ref},
            index=ref_q.index,
        )
        fig, axs = plot_resampled_timeseries(
            ref_plot,
            variables=["Q", "Q_filtered"],
            colors=[COLORS[0]] * 2,
            ylabels={
                "Q": "$Q~[g/m^3]$",
                "Q_filtered": "$Q^{>}~[g/m^3]$",
            },
            resampling="1min",
        )

    # %%
    # ---- Flag contamination periods ----------------------------------------
    df = flag_contamination_periods(
        df,
        q_col="Q",
        contamination_thresh=contamination_thresh,
        delta_t=DELTA_T_RL,
        rm_window_h=CONTAM_RM_WINDOW_H,
        lag_h=CONTAM_LAG_H,
    )

    # Diagnostic plot
    if is_interactive():
        plot_resampled_timeseries(
            df,
            variables=["Q", "flag"],
            ylabels={
                "Q": "$Q~[g/m^3]$",
                "z_modified": "$\hat{z}_{Q}$",
                "flag": "Remove",
            },
            resampling="1min",
        )

        day = df.loc["2006-04-25":"2006-04-25"].copy()
        plot_resampled_timeseries(
            day,
            variables=["Q", "flag"],
            ylabels={"Q": "$Q~[g/m^3]$", "flag": "Remove"},
            resampling="100ms",
        )

    # %%
    # ---- Split into 30-min segments -----------------------------
    segments = split_into_valid_segments(
        df,
        cols=["u", "v", "w", "T", "CO2", "Q", "P"],
        segment_freq="30min",
        saveindex=OUTPUT_DIR / "RL_30min_segments_index.txt",
    )

    # %%
    logger.info(f"Total 30-min segments: {len(segments)}")
    cleaned_segments, run_summary = process_all_runs(
        np.arange(len(segments)),
        lambda idx: segments[idx],
        z_eff=Z_REF - D,
        delta_t=DELTA_T_RL,
        preprocessing=preprocessing,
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
        cols_stat = [f"{metric}_{var}" for var in ["ur", "w", "T", "Q_corr"]]
        run_summary[f"{metric}_ok"] = (run_summary[cols_stat] < thresh).all(axis=1)
    logger.info(
        f'{len(run_summary[run_summary["rvs_ok"] & run_summary["sf2fd_ok"]])} runs satisfying RVS  < {THRESH_RVS} and SF2FD < {THRESH_SF2FD}'
    )

    valid = run_summary.query(
        f"abs(stab) <= {STABILITY_THRESH} and rvs_ok and sf2fd_ok"
    ).drop(columns="run_id")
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
