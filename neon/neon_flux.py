#!/usr/bin/env python3
"""Download NEON eddy-covariance data (DP4.00200.001) and export footprint stats.

Command line:
    python neon_flux.py 2025
    python neon_flux.py 2023 2024 2025 --site CPER --outdir ./data/neon/flux
    python neon_flux.py 2025 --no-download      # only use files already on disk
    python neon_flux.py 2025 --cleanup          # delete downloads once the CSV is written

As a library:
    from neon_flux import process_year
    csv_path = process_year(2025, site="CPER")

Output: one CSV per site and year, {outdir}/{SITE}_{YEAR}-stat.csv (see stat_csv_path).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import zipfile
from pathlib import Path

import neonutilities as nu
import pandas as pd

PRODUCT_ID = "DP4.00200.001"
DEFAULT_SITE = "CPER"
DEFAULT_SAVEPATH = Path("/mnt/shared/home/andria/projects/irreversibility/data/neon/flux_temp")
DEFAULT_OUTDIR = Path("./data/neon/flux")
STACK_SUBDIR = "filesToStack00200"  # folder created by nu.zips_by_product


# --------------------------------------------------------------------------
# Authentication
# --------------------------------------------------------------------------

def get_token(service: str = "api-tokens", key: str = "neon") -> str | None:
    """Return the NEON API token from $NEON_TOKEN, else from the keyring.

    Returns None if neither is available (downloads still work, just slower).
    """
    token = os.environ.get("NEON_TOKEN")
    if token:
        return token
    try:
        result = subprocess.run(
            ["secret-tool", "lookup", "service", service, "key", key],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


# --------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------

def h5_pattern(site: str) -> re.Pattern:
    """Match monthly HDF5 files, capturing (month, timestamp).

    e.g. NEON.D10.CPER.DP4.00200.001.nsae.2020-04.basic.20231226T205041Z.h5
    """
    return re.compile(
        rf"NEON\.D\d+\.{re.escape(site)}\.DP4\.00200\.001\.nsae\."
        rf"(\d{{4}}-\d{{2}})\.basic\.(\w+)\.h5(\.gz)?$"
    )


def zip_pattern(site: str) -> re.Pattern:
    """Match downloaded monthly zip files (any release).

    e.g. NEON.D10.CPER.DP4.00200.001.2020-04.basic.20231226T205041Z.RELEASE-2026.zip
    """
    return re.compile(
        rf"NEON\.D\d+\.{re.escape(site)}\.DP4\.00200\.001\."
        rf"\d{{4}}-\d{{2}}\.basic\..*\.zip$"
    )


def find_h5_files(stack_dir: Path, site: str) -> dict[str, list[tuple[str, Path]]]:
    """Return {month: [(timestamp, path), ...]} for HDF5 files in stack_dir."""
    pattern = h5_pattern(site)
    found: dict[str, list[tuple[str, Path]]] = {}
    for path in stack_dir.rglob("*"):
        match = pattern.search(path.name)
        if match:
            month, timestamp = match.group(1), match.group(2)
            found.setdefault(month, []).append((timestamp, path))
    return found


def month_ranges(months: list[pd.Period]) -> list[tuple[str, str]]:
    """
    Group monthly periods into contiguous ("YYYY-MM", "YYYY-MM") ranges.
    e.g. ["2025-01", "2025-02", "2025-03", "2025-10", "2025-11"]-->
    [("2025-01", "2025-03"), ("2025-10", "2025-11")]
    
    """
    ranges: list[list[pd.Period]] = []
    for month in sorted(months):
        if ranges and month == ranges[-1][1] + 1:
            ranges[-1][1] = month
        else:
            ranges.append([month, month])
    return [(a.strftime("%Y-%m"), b.strftime("%Y-%m")) for a, b in ranges]


# --------------------------------------------------------------------------
# Download and file housekeeping
# --------------------------------------------------------------------------

def download_missing(year: int, site: str, savepath: Path, token: str | None) -> None:
    """Download the months of `year` that are not already on disk."""
    last_month = min(pd.Period(f"{year}-12", freq="M"), pd.Period.now(freq="M"))
    wanted = pd.period_range(f"{year}-01", last_month, freq="M")
    have = find_h5_files(savepath / STACK_SUBDIR, site)
    missing = [m for m in wanted if m.strftime("%Y-%m") not in have]

    print(f"[{year}] Already have {len(wanted) - len(missing)} of {len(wanted)} months")
    for start, end in month_ranges(missing):
        print(f"[{year}] Downloading {start} to {end}")
        nu.zips_by_product(
            dpid=PRODUCT_ID,
            site=site,
            startdate=start,
            enddate=end,
            package="basic",
            savepath=str(savepath),
            check_size=False,
            token=token,
        )


def extract_zips(stack_dir: Path, site: str) -> None:
    """Extract downloaded zip files in place and delete the zips."""
    pattern = zip_pattern(site)
    for zip_path in [p for p in stack_dir.rglob("*.zip") if pattern.match(p.name)]:
        print(f"Extracting {zip_path.name}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(zip_path.parent)
        zip_path.unlink()


def remove_duplicates(stack_dir: Path, site: str) -> None:
    """Keep only the newest file for each month (timestamps sort chronologically)."""
    for entries in find_h5_files(stack_dir, site).values():
        for _, path in sorted(entries)[:-1]:
            print(f"Removing older duplicate: {path.name}")
            path.unlink()


def tidy_stack_dir(stack_dir: Path, site: str) -> None:
    """Extract any pending zips, then drop older duplicates."""
    extract_zips(stack_dir, site)
    remove_duplicates(stack_dir, site)


def delete_year_files(stack_dir: Path, site: str, year: int) -> int:
    """Delete the downloaded files of one site and year. Returns how many were removed."""
    removed = 0
    for month, entries in find_h5_files(stack_dir, site).items():
        if month.startswith(f"{year}-"):
            for _, path in entries:
                path.unlink()
                removed += 1
    return removed


# --------------------------------------------------------------------------
# Processing
# --------------------------------------------------------------------------

def stack_footprint_stats(files: list[Path], site: str) -> pd.DataFrame:
    """Stack DP04 HDF5 files and return timeBgn plus the footprint stat columns."""
    stacked = nu.stack_eddy(filepath=[str(f) for f in files], level="dp04")
    df = stacked[site]

    columns = ["timeBgn"] + [c for c in df.columns if "foot.stat" in c]
    out = df[columns].copy()
    out["timeBgn"] = pd.to_datetime(out["timeBgn"]).dt.tz_localize(None)
    out.columns = [c.split(".")[-1] for c in out.columns]
    return out


def stat_csv_path(outdir: Path | str, year: int, site: str = DEFAULT_SITE) -> Path:
    """Path of the footprint CSV for one site and year, e.g. CPER_2025-stat.csv."""
    return Path(outdir) / f"{site}_{year}-stat.csv"


def process_year(
    year: int,
    site: str = DEFAULT_SITE,
    savepath: Path | str = DEFAULT_SAVEPATH,
    outdir: Path | str = DEFAULT_OUTDIR,
    token: str | None = None,
    download: bool = True,
    cleanup: bool = False,
) -> Path:
    """Run the full pipeline for one year and return the path of the CSV written."""
    savepath, outdir = Path(savepath), Path(outdir)
    stack_dir = savepath / STACK_SUBDIR
    savepath.mkdir(parents=True, exist_ok=True)

    tidy_stack_dir(stack_dir, site)  # handle leftovers from an earlier run
    if download:
        download_missing(year, site, savepath, token or get_token())
        tidy_stack_dir(stack_dir, site)

    files = [
        path
        for month, entries in sorted(find_h5_files(stack_dir, site).items())
        if month.startswith(f"{year}-")
        for _, path in entries
    ]
    if not files:
        raise FileNotFoundError(f"No {site} files for {year} in {stack_dir}")

    print(f"[{year}] Stacking {len(files)} monthly files")
    df = stack_footprint_stats(files, site)

    outdir.mkdir(parents=True, exist_ok=True)
    out_path = stat_csv_path(outdir, year, site)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(out_path)  # never leave a truncated CSV under the final name

    if cleanup:
        removed = delete_year_files(stack_dir, site, year)
        print(f"[{year}] Deleted {removed} downloaded files")
    return out_path


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NEON flux data and export footprint statistics."
    )
    parser.add_argument("years", nargs="+", type=int, help="Year(s) to process, e.g. 2025")
    parser.add_argument("--site", default=DEFAULT_SITE, help=f"NEON site code (default: {DEFAULT_SITE})")
    parser.add_argument("--savepath", type=Path, default=DEFAULT_SAVEPATH,
                        help=f"Where raw data is stored (default: {DEFAULT_SAVEPATH})")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help=f"Where CSVs are written (default: {DEFAULT_OUTDIR})")
    parser.add_argument("--no-download", action="store_true",
                        help="Skip downloading; only use files already on disk")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete the downloaded files of each year after its CSV is written")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    token = None if args.no_download else get_token()
    for year in args.years:
        out_path = process_year(
            year,
            site=args.site,
            savepath=args.savepath,
            outdir=args.outdir,
            token=token,
            download=not args.no_download,
            cleanup=args.cleanup,
        )
        print(f"[{year}] Wrote {out_path}")


if __name__ == "__main__":
    main()
