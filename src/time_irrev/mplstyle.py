"""
mplstyle.py
-----------
Publication-quality Matplotlib theme for atmospheric turbulence figures.

Applies Science / Physical Review Letters conventions:
  - Small, tight figures (fits two-column journal layout)
  - Inward ticks on all four axes sides
  - Light font weight (Fira Sans or any system font)
  - Clean legend with no frame

Usage
-----
>>> from time_irrev.mplstyle import apply_style
>>> apply_style()                        # default Fira Sans
>>> apply_style(family="DejaVu Sans")    # fall back to system font
>>> apply_style(colors=["#ff0000", ...]) # custom colour cycle
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler


_DEFAULT_COLORS: list[str] = [
    "#0C5DA5",
    "#00B945",
    "#FF9500",
    "#FF2C00",
    "#845B97",
    "#474747",
    "#9e9e9e",
]

_DEFAULT_LINESTYLES: list[str] = ["-", "--", ":", "-.", "-", "--", ":"]


def apply_style(
    family: str | None = "Fira Sans",
    colors: list[str] | None = None,
) -> None:
    """
    Configure Matplotlib rc parameters for publication figures.

    Parameters
    ----------
    family : str or None
        Font family name.  Falls back gracefully when not installed.
    colors : list of str or None
        Hex colour cycle.  Defaults to the project palette.
    """
    colors = colors or _DEFAULT_COLORS

    plt.rcParams.update(
        {
            # Figure geometry
            "figure.figsize": (4.25279, 2.628),
            "figure.dpi": 200,
            # Colour / line-style cycle
            "axes.prop_cycle": cycler(color=colors)
            + cycler(ls=_DEFAULT_LINESTYLES),
            # Font
            "font.size": 8,
            "font.family": family if family else "sans-serif",
            "font.weight": "300",
            "axes.labelweight": "300",
            "axes.titleweight": "300",
            # Ticks
            "xtick.direction": "in",
            "xtick.major.size": 3,
            "xtick.major.width": 0.5,
            "xtick.minor.size": 1.5,
            "xtick.minor.width": 0.5,
            "xtick.minor.visible": True,
            "xtick.top": True,
            "ytick.direction": "in",
            "ytick.major.size": 3,
            "ytick.major.width": 0.5,
            "ytick.minor.size": 1.5,
            "ytick.minor.width": 0.5,
            "ytick.minor.visible": True,
            "ytick.right": True,
            # Lines / axes
            "axes.linewidth": 0.5,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.0,
            # Legend
            "legend.frameon": False,
            # Save
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )
