"""
io.py
-----
Serialisation helpers for saving and loading result dictionaries that may
contain nested NumPy arrays.

Functions
---------
save_results  : Write a result dict to a JSON file (NumPy → list conversion).
load_results  : Read a JSON file back into a result dict (list → NumPy conversion).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _numpy_to_serialisable(obj: Any) -> Any:
    """Recursively convert NumPy arrays to plain Python lists."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _numpy_to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        converted = [_numpy_to_serialisable(item) for item in obj]
        return tuple(converted) if isinstance(obj, tuple) else converted
    return obj


def _lists_to_numpy(obj: Any) -> Any:
    """Recursively convert plain lists back to NumPy arrays where possible."""
    if isinstance(obj, dict):
        return {k: _lists_to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        try:
            arr = np.array(obj)
            if arr.dtype != object:
                return arr
        except (ValueError, TypeError):
            pass
        return [_lists_to_numpy(item) for item in obj]
    return obj


def save_results(
    outdir: str | Path,
    results: dict[str, Any],
    station_id: str,
    fname_template: str = "{station_id}_results.json",
) -> Path:
    """
    Serialise *results* to ``outdir / fname_template.format(station_id=…)``.

    Parameters
    ----------
    outdir : path-like
        Directory for the output file (created if absent).
    results : dict
        Result dictionary; may contain nested NumPy arrays.
    station_id : str
        Station or run identifier embedded in the filename.
    fname_template : str
        Filename template; ``{station_id}`` is replaced at call time.

    Returns
    -------
    Path
        Absolute path of the written file.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / fname_template.format(station_id=station_id)
    with open(outfile, "w") as fh:
        json.dump(_numpy_to_serialisable(results), fh, indent=4)
    return outfile


def load_results(
    outdir: str | Path,
    station_id: str,
    fname_template: str = "{station_id}_results.json",
) -> dict[str, Any]:
    """
    Load a previously saved result dictionary.

    Parameters
    ----------
    outdir : path-like
        Directory that contains the file.
    station_id : str
        Station or run identifier used in the filename.
    fname_template : str
        Filename template matching the one used in :func:`save_results`.

    Returns
    -------
    dict
        Result dictionary with plain lists converted back to NumPy arrays.

    Raises
    ------
    FileNotFoundError
        If the expected file does not exist.
    """
    filepath = Path(outdir) / fname_template.format(station_id=station_id)
    if not filepath.exists():
        raise FileNotFoundError(f"Results file not found: {filepath}")
    with open(filepath) as fh:
        data = json.load(fh)
    return _lists_to_numpy(data)
