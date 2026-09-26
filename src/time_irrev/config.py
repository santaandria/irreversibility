"""
config.py
---------
Project-wide constants, instrument metadata, and output paths.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
OUTPUT_DIR: Path = Path("output/time_reversibility")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Duke Forest Hardwood tower  (roughness-layer dataset)
# ---------------------------------------------------------------------------
FSAMP_RL: int = 10  # Sampling frequency [Hz]
DELTA_T_RL: float = 1.0 / FSAMP_RL  # Sampling interval [s]
HC: float = 33.0  # Mean canopy height [m]
Z_REF: float = 40.0  # Measurement height [m]
D: float = (2 / 3) * HC  # Zero-plane displacement height [m]

# ---------------------------------------------------------------------------
# Grass-site surface-layer dataset  (Zorzetto et al., PRF 2018)
# ---------------------------------------------------------------------------
FSAMP_SL: int = 56  # Sampling frequency [Hz]
DELTA_T_SL: float = 1.0 / FSAMP_SL
Z_REF_SL: float = 5.2  # Measurement height [m]

# ---------------------------------------------------------------------------
# ARPAV precipitation dataset  (Veneto, Italy)
# ---------------------------------------------------------------------------
DELTA_T_PRCP: float = 5.0 / 60.0  # 5-minute intervals expressed in hours

# ---------------------------------------------------------------------------
# Plotting palette  (colour-blind-friendly, publication-quality)
# ---------------------------------------------------------------------------
COLORS: list[str] = [
    "#0C5DA5",  # blue
    "#FF2C00",  # red
    "#00B945",  # green
    "#FF9500",  # orange
    "#474747",  # dark grey
    "#9e9e9e",  # light grey
    "#845B97",  # purple
]

MARKERS: list[str] = ["o", "s", "^", "D", "v"]

# ---------------------------------------------------------------------------
# Irreversibility analysis: binning defaults
# ---------------------------------------------------------------------------
N_BINS_X: int = 10  # State-space bins for KL-divergence
N_BINS_DX: int = 10  # Increment bins for KL-divergence
N_BINS_COPULA: int = 10  # Bins for copula-based Hellinger distance
EPS_SCALE: float = 1e-3  # Tie-breaking jitter scale
