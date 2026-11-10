#!/usr/bin/env python3
# python neon/neon_years.py 2016 2025 --select-only
# python neon_years.py 2016 2025 -- --workers 34 --download-workers 4 --max-memory-gb 90
"""Run neon_runs.py over a range of years, keeping only the high-pass filtered runs.

Command line (both years included):
    python neon_years.py 2014 2024 --select-only     # step 1 only: footprint CSVs and run counts
    python neon_years.py 2014 2024
    python neon_years.py 2014 2024 -- --workers 8 --download-workers 4 --max-memory-gb 90

Everything after `--` is passed to every neon_runs.py job (workers, memory,
selection thresholds, high-pass settings, --dry-run, --months, --max-runs, ...).

Step 1, selection: for each year, obtain the footprint CSV (neon_flux; the DP4
downloads are deleted once the CSV is written) and count the runs that pass
neon_runs' selection criteria, built from the same options as the jobs.
Years run concurrently (--flux-workers). The counts are written to
{metadata}/{SITE}_{first}-{last}_selection.csv. Years without footprint data or
without selected runs are skipped in step 2.

Step 2, extraction: one neon_runs.py job per year, one year after another.
Each job downloads several months at once and filters local-day sections in
several worker processes, sized to the memory available, as usual. Every job
gets:
    --high-pass --high-pass-flat --no-keep-unfiltered --format parquet
    --cleanup-raw --no-flux-download and the directories below
After each year, the daily files of that year still in the work folder (for
example from failed months) are deleted, so a re-run downloads them again.

Outputs
    {outdir}/{SITE}_{YYYYMMDDTHHMMSS}Z_20hz.parquet  every filtered run of every year,
                                                    raw run means in df.attrs["raw_mean"]
    {metadata}/{SITE}/{YEAR}/                       manifest, gap diagnostics and
                                                    settings of each year
    {metadata}/{SITE}_{first}-{last}_selection.csv  step 1 counts
    {metadata}/{SITE}_{first}-{last}_summary.csv    outcome of each year
    {flux_dir}/{SITE}_{YEAR}-stat.csv               footprint CSVs (the selection input)
Not kept: unfiltered runs, daily .h5/.h5.gz files, DP4 zips and .h5 files.
Downloads go to --work-dir, a folder this script creates and marks as its
own; it refuses a non-empty folder it did not create, so existing raw data
are never deleted.

Re-running the same command resumes: finished years and runs are reused from
the manifests (see NEON_RUNS.md, section 11).

Exit status: 0 when every year finished cleanly, 2 when some runs or years
need attention (see the summary), 1 when a job failed fatally.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import logging
import multiprocessing as mp
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pandas as pd

import neon_runs

log = logging.getLogger("neon_years")

# ---------------------------------------------------------------------------
# Configuration (edit here; flags override)
# ---------------------------------------------------------------------------

SITE = neon_runs.DEFAULT_SITE
_DATA = neon_runs.DEFAULT_OUTDIR.parent
OUTPUT_DIR = _DATA / "runs20hz_highpass_all"             # filtered runs only, all years
METADATA_DIR = _DATA / "runs20hz_highpass_all_metadata"  # manifests etc., per SITE/YEAR
WORK_DIR = _DATA / "neon_years_work"                     # downloads, deleted as processed
FLUX_DIR = neon_runs.DEFAULT_FLUX_DIR                    # {SITE}_{YEAR}-stat.csv, kept
FLUX_WORKERS = 2                                         # years whose footprint data download at once

WORK_MARKER = ".neon_years_work"
NEON_RUNS = Path(neon_runs.__file__).resolve()

# Set by this script for every job; not accepted after `--`.
RESERVED = {
    "--site", "--outdir", "--high-pass-outdir", "--raw-dir", "--flux-dir", "--flux-csv",
    "--flux-savepath", "--format", "--high-pass", "--no-high-pass", "--high-pass-flat",
    "--no-high-pass-flat", "--keep-unfiltered", "--no-keep-unfiltered", "--cleanup-raw",
    "--flux-cleanup", "--no-flux-download", "--days", "--download-only", "--plan-csv",
}


def job_options(args: argparse.Namespace) -> list[str]:
    return [
        "--site", args.site, "--outdir", str(args.metadata_dir),
        "--high-pass", "--high-pass-flat", "--no-keep-unfiltered",
        "--high-pass-outdir", str(args.outdir), "--format", "parquet",
        "--raw-dir", str(args.work_dir / "turb20hz"), "--cleanup-raw",
        "--flux-dir", str(args.flux_dir), "--no-flux-download",
    ]


# ---------------------------------------------------------------------------
# Work folder (the only place where this script deletes anything)
# ---------------------------------------------------------------------------

def claim_work_dir(work_dir: Path) -> None:
    marker = work_dir / WORK_MARKER
    if marker.is_file():
        return
    if work_dir.exists() and any(work_dir.iterdir()):
        raise SystemExit(
            f"--work-dir {work_dir} is not empty and was not created by neon_years.py. Downloads in "
            "the work folder are deleted once processed, so give a new or empty folder.")
    work_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("Created by neon_years.py: downloads here are deleted once processed.\n")


def purge_year(work_dir: Path, site: str, year: int) -> None:
    """Delete the year's daily files and month locks left in the work folder."""
    raw_dir = work_dir / "turb20hz"
    if not (work_dir / WORK_MARKER).is_file() or not raw_dir.is_dir():
        return
    pattern = re.compile(rf"(NEON\.D\d\d\.{re.escape(site)}\.IP0\.00200\.001\.ecte\.{year}-\d\d-\d\d"
                         rf"\.l0p\.h5(\.gz)?|\.neon_month_{re.escape(site)}_{year}-\d\d\.lock)$")
    paths = [p for p in raw_dir.iterdir() if p.is_file() and pattern.match(p.name)]
    nbytes = sum(p.stat().st_size for p in paths)
    for path in paths:
        path.unlink()
    if paths:
        log.info("[%d] Deleted %d files (%.1f GB) left in %s", year, len(paths), nbytes / 1e9, raw_dir)


def remove_flux_download(work_dir: Path, year: int) -> None:
    path = work_dir / "flux_download" / str(year)
    if (work_dir / WORK_MARKER).is_file() and path.is_dir():
        shutil.rmtree(path)


# ---------------------------------------------------------------------------
# Step 1: footprint CSVs and selection (one process per year)
# ---------------------------------------------------------------------------

def select_year(year: int, neon_argv: list[str], work_dir: Path) -> dict:
    """Footprint CSV and selected-run count of one year. Never raises."""
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)-7s [{year}] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout, force=True)
    logging.getLogger("neon_runs").setLevel(logging.WARNING)
    args = neon_runs.parse_args([str(year), *neon_argv])
    row = {"year": year, "selection": "ok", "footprint_intervals": None, "selected_runs": None,
           "first_run_utc": "", "last_run_utc": "", "error": ""}
    try:
        stats = neon_runs.load_footprint(year, args.site, args.flux_dir,
                                         work_dir / "flux_download" / str(year),
                                         download=True, cleanup=True)
        selected = neon_runs.select_runs(stats, neon_runs.selection_config(args))
    except FileNotFoundError as exc:
        no_data = str(exc).startswith(f"No {args.site} files for {year}")
        if no_data:
            remove_flux_download(work_dir, year)
        row.update(selection="no_flux_data" if no_data else "error", error=str(exc))
        return row
    except Exception as exc:  # noqa: BLE001 - reported in the summary
        row.update(selection="error", error=f"{type(exc).__name__}: {exc}")
        return row
    remove_flux_download(work_dir, year)
    row.update(footprint_intervals=len(stats), selected_runs=len(selected))
    if len(selected):
        row.update(first_run_utc=neon_runs.iso(selected["timeBgn"].min()),
                   last_run_utc=neon_runs.iso(selected["timeBgn"].max()))
    return row


def select_years(years: list[int], neon_argv: list[str], args: argparse.Namespace) -> pd.DataFrame:
    log.info("Step 1: footprint CSVs and selection for %d-%d, %d years at once",
             years[0], years[-1], args.flux_workers)
    rows = []
    with cf.ProcessPoolExecutor(args.flux_workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(select_year, y, neon_argv, args.work_dir): y for y in years}
        for future in cf.as_completed(futures):
            row = future.result()
            rows.append(row)
            log.info("[%d] %s: %s selected runs %s", row["year"], row["selection"],
                     row["selected_runs"] if row["selected_runs"] is not None else "-",
                     row["error"][:200])
    table = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    table["selected_runs"] = table["selected_runs"].astype("Int64")
    table["footprint_intervals"] = table["footprint_intervals"].astype("Int64")
    return table


# ---------------------------------------------------------------------------
# Step 2: one neon_runs.py job per year
# ---------------------------------------------------------------------------

_child: subprocess.Popen | None = None
_stop_signal: int | None = None


def _forward(signum, _frame) -> None:
    """Pass SIGTERM/SIGHUP to the running job (it saves its manifest) and stop after it."""
    global _stop_signal
    _stop_signal = signum
    log.error("Received signal %d; stopping after the current job saves its manifest", signum)
    if _child is not None and _child.poll() is None:
        _child.send_signal(signum)


def run_year(year: int, cmd: list[str]) -> int:
    global _child
    log.info("[%d] Step 2: %s", year, " ".join(cmd))
    _child = subprocess.Popen(cmd)
    try:
        return _child.wait()
    except KeyboardInterrupt:  # the job got SIGINT too; let it save its manifest
        _child.wait()
        raise
    finally:
        _child = None


def year_outcome(args: argparse.Namespace, year: int) -> dict:
    manifest = args.metadata_dir / args.site / str(year) / f"{args.site}_{year}_manifest.csv"
    if not manifest.is_file():
        return {}
    m = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    counts = m["hp_status"].value_counts().to_dict() if "hp_status" in m else {}
    return {"manifest": str(manifest),
            "filtered_files": len(list(args.outdir.glob(f"{args.site}_{year}*_20hz.parquet"))),
            **{f"hp_{k}": v for k, v in sorted(counts.items())}}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    own, neon_argv = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv \
        else (argv, [])
    p = argparse.ArgumentParser(
        description="Run neon_runs.py for a range of years, keeping only high-pass filtered runs.",
        epilog="Options after -- go to every neon_runs.py job (see python neon_runs.py --help).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("first_year", type=int)
    p.add_argument("last_year", type=int, help="included")
    p.add_argument("--site", default=SITE)
    p.add_argument("--outdir", type=Path, default=OUTPUT_DIR, help="filtered runs of all years")
    p.add_argument("--metadata-dir", type=Path, default=METADATA_DIR,
                   help="manifests, settings, and summaries (the jobs' --outdir)")
    p.add_argument("--work-dir", type=Path, default=WORK_DIR,
                   help="downloads; created and owned by this script")
    p.add_argument("--flux-dir", type=Path, default=FLUX_DIR, help="footprint CSVs (kept)")
    p.add_argument("--flux-workers", type=int, default=FLUX_WORKERS,
                   help="years whose footprint data are prepared at once in step 1")
    p.add_argument("--select-only", action="store_true", help="stop after step 1")
    args = p.parse_args(own)
    if args.last_year < args.first_year:
        p.error("last_year must not be before first_year")
    if args.flux_workers < 1:
        p.error("--flux-workers must be >= 1")
    for name in ("outdir", "metadata_dir", "work_dir", "flux_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if len({args.outdir, args.metadata_dir, args.work_dir}) < 3:
        p.error("--outdir, --metadata-dir and --work-dir must be different folders")
    reserved = sorted({a.split("=")[0] for a in neon_argv} & RESERVED)
    if reserved:
        p.error(f"set by neon_years.py, not accepted after --: {', '.join(reserved)}")
    return args, neon_argv


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    neon_argv = job_options(args) + extra
    neon_runs.parse_args([str(args.first_year), *neon_argv])  # options errors before any work
    if not any(a.split("=")[0] == "--domain" for a in extra):
        # once for all jobs: the work folder is emptied after each year, so the
        # jobs could not read the domain from file names
        domain = neon_runs.infer_domain(args.site, args.work_dir / "turb20hz",
                                        args.work_dir / "flux_download", allow_network=True)
        log.info("NEON domain of %s: %s", args.site, domain)
        neon_argv += ["--domain", domain]
    years = list(range(args.first_year, args.last_year + 1))
    dry_run = "--dry-run" in extra
    claim_work_dir(args.work_dir)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.site}_{years[0]}-{years[-1]}"

    selection = select_years(years, neon_argv, args)
    selection_path = args.metadata_dir / f"{tag}_selection.csv"
    selection.to_csv(selection_path, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(selection.drop(columns=["error"]).to_string(index=False))
    log.info("Selection written to %s", selection_path)
    if args.select_only:
        return 0 if (selection["selection"] != "error").all() else 2

    signal.signal(signal.SIGTERM, _forward)
    signal.signal(signal.SIGHUP, _forward)
    rows = []
    try:
        for row in selection.to_dict("records"):
            year = row["year"]
            if row["selection"] != "ok" or not row["selected_runs"]:
                rows.append(row | {"job_exit": None})
                continue
            code = run_year(year, [sys.executable, str(NEON_RUNS), str(year), *neon_argv])
            if not dry_run and code in (0, 2) and _stop_signal is None:
                purge_year(args.work_dir, args.site, year)  # kept for a resume otherwise
            rows.append(row | {"job_exit": code} | year_outcome(args, year))
            log.info("[%d] Job finished with exit status %d", year, code)
            if _stop_signal is not None:
                return 128 + _stop_signal
    except KeyboardInterrupt:
        log.error("Interrupted; re-run the same command to resume")
        return 130
    finally:
        if rows:
            summary = pd.DataFrame(rows).drop(columns=["error"])
            summary["job_exit"] = summary["job_exit"].astype("Int64")
            summary_path = args.metadata_dir / f"{tag}_summary.csv"
            summary.to_csv(summary_path, index=False)
            with pd.option_context("display.width", 200):
                print(summary.drop(columns=["manifest", "first_run_utc", "last_run_utc"],
                                   errors="ignore").to_string(index=False))
            log.info("Summary written to %s; filtered runs in %s", summary_path, args.outdir)

    codes = [r["job_exit"] for r in rows if r["job_exit"] is not None]
    if any(c not in (0, 2) for c in codes):
        return 1
    return 2 if any(c == 2 for c in codes) or (selection["selection"] == "error").any() else 0


if __name__ == "__main__":
    sys.exit(main())
