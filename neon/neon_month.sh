#!/usr/bin/env bash
# Download one month of NEON 20 Hz eddy-covariance L0p files (IP0.00200.001).
#
# Usage:   ./neon_month.sh SITE DOMAIN YYYY-MM [OUTDIR]
# Example: ./neon_month.sh CPER D10 2022-04 /mnt/shared/data/neon
#
# - Keeps only the extracted .h5 files; each .gz is removed after extraction.
# - Skips days already downloaded and verified.
# - Resumes partial downloads.
# - Logs days that are missing on the server instead of stopping.

set -uo pipefail

SITE="${1:?site code, e.g. CPER}"
DOMAIN="${2:?domain, e.g. D10}"
MONTH="${3:?month as YYYY-MM, e.g. 2022-04}"
OUTDIR="${4:-/mnt/shared/data/neon}"

BASE="https://storage.googleapis.com/neon-sae-files/ods/dataproducts/IP0"
mkdir -p "$OUTDIR"
cd "$OUTDIR" || exit 1

FAILED=()
day="${MONTH}-01"
end=$(date -d "${MONTH}-01 +1 month" +%F)   # GNU date (Linux)

while [[ "$day" < "$end" ]]; do
  fname="NEON.${DOMAIN}.${SITE}.IP0.00200.001.ecte.${day}.l0p.h5.gz"
  url="${BASE}/${day}/${SITE}/${fname}"
  h5="${fname%.gz}"

  if [[ -f "$h5" ]]; then
    echo "[skip] $h5 already extracted"
  else
    # Download unless a complete, valid .gz is already here
    if ! { [[ -f "$fname" ]] && gzip -t "$fname" 2>/dev/null; }; then
      echo "[get ] $day"
      if ! curl --fail --location --retry 3 --silent --show-error \
                --continue-at - --output "$fname" "$url"; then
        echo "[miss] $day (not available or download failed)"
        rm -f "$fname"
        FAILED+=("$day")
        day=$(date -d "$day +1 day" +%F)
        continue
      fi
    fi

    if gzip -t "$fname"; then
      # -d without -k: extracts the .h5 and deletes the .gz on success
      gzip -d "$fname" && echo "[ok  ] $h5"
    else
      echo "[bad ] $fname failed integrity check, removing"
      rm -f "$fname"
      FAILED+=("$day")
    fi
  fi

  day=$(date -d "$day +1 day" +%F)
done

echo
if ((${#FAILED[@]})); then
  echo "Days not retrieved (${#FAILED[@]}): ${FAILED[*]}"
  echo "Re-run the same command to retry them."
else
  echo "All days for $SITE $MONTH downloaded."
fi