#!/usr/bin/env bash
# Downloads the licence-gated files with YOUR account on https://icon.is.tue.mpg.de/
# (register there and accept the SMPL, SMPL-X, SMPLify, PIXIE and CAPE terms first).
#
#   ECON models + body models : ECON's own fetch_data.sh (SMPL, SMPL-X, ECON ckpts, PIXIE, PyMAF-X)
#   CAPE test set             : the same archive ICON's fetch_cape.sh downloads (icon_test.zip)
#
# Credentials come from env vars so nothing is typed into the script:
#   ICON_USER, ICON_PASS            (required)
#   CAPE_USER, CAPE_PASS            (optional, default to the ICON ones)
#   FETCH_CAPE=1|0                  (default 1)
# Re-running skips anything already downloaded.

set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$REPO/work}"
ECON_DIR="${ECON_DIR:-$WORK/ECON}"
FETCH_CAPE="${FETCH_CAPE:-1}"
CAPE_USER="${CAPE_USER:-$ICON_USER}"
CAPE_PASS="${CAPE_PASS:-$ICON_PASS}"

: "${ICON_USER:?set ICON_USER (your icon.is.tue.mpg.de username)}"
: "${ICON_PASS:?set ICON_PASS}"
cd "$ECON_DIR"

check() {  # prints OK/MISSING for each required file, returns 1 if any is missing
  local missing=0
  for f in "$@"; do
    if [[ -e "$f" ]]; then echo "  OK       $f"; else echo "  MISSING  $f"; missing=1; fi
  done
  return $missing
}

ECON_FILES=(
  data/ckpt/normal.ckpt
  data/smpl_related/models/smplx/SMPLX_NEUTRAL.npz
  data/smpl_related/smpl_data/smplx_faces.npy
  data/HPS/pixie_data
)

echo "== ECON models and body models =="
if check "${ECON_FILES[@]}" >/dev/null; then
  echo "already present"
else
  # fetch_data.sh asks for username then password with `read`; feed them on stdin.
  printf '%s\n%s\n' "$ICON_USER" "$ICON_PASS" | bash fetch_data.sh
fi
if ! check "${ECON_FILES[@]}"; then
  echo "Some ECON files are missing. Usually this means wrong credentials, or a licence not"
  echo "accepted on icon.is.tue.mpg.de (each of SMPL, SMPL-X, SMPLify, PIXIE needs its box ticked)."
  echo "Delete the half-downloaded data/ folder before retrying."
  exit 1
fi
[[ -e data/ckpt/ifnet.ckpt ]] || echo "  note: data/ckpt/ifnet.ckpt not found; only the ECON_EX variant (default) will run."

if [[ "$FETCH_CAPE" == "1" ]]; then
  echo "== CAPE test set (ICON/ECON protocol) =="
  if [[ -d data/cape && -n "$(ls -A data/cape 2>/dev/null)" ]]; then
    echo "already present"
  else
    # --post-file keeps the password out of the process list
    umask 077
    POST="$(mktemp)"
    python3 - "$CAPE_USER" "$CAPE_PASS" > "$POST" <<'PY'
import sys, urllib.parse
print(urllib.parse.urlencode({"username": sys.argv[1], "password": sys.argv[2]}), end="")
PY
    wget --post-file "$POST" \
      'https://download.is.tue.mpg.de/download.php?domain=cape&resume=1&sfile=icon_test.zip' \
      -O data/icon_test.zip --no-check-certificate --continue
    rm -f "$POST"
    if ! unzip -tq data/icon_test.zip >/dev/null 2>&1; then
      echo "Downloaded file is not a zip (wrong credentials or CAPE licence not accepted)."
      rm -f data/icon_test.zip; exit 1
    fi
    unzip -q data/icon_test.zip -d data/
    rm -f data/icon_test.zip
  fi
  echo "CAPE folders found:"
  ls -d data/cape* 2>/dev/null || true
  check data/cape/all.txt data/cape/scans data/cape_3views || {
    echo "CAPE layout differs from what ECON's benchmark expects (data/cape/{all.txt,scans,smpl}, data/cape_3views)."
    echo "Check the listing above and move folders accordingly."; exit 1; }
fi
echo "Done."
