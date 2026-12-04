#!/usr/bin/env bash
# Download only the first N slices of the MPD from Kaggle (NOT the full 35 GB).
#
# Prerequisites (once):
#   pip install kaggle
#   Kaggle > Settings > API > "Create New Token" -> put kaggle.json in ~/.kaggle/
#   chmod 600 ~/.kaggle/kaggle.json
#
# Usage:  bash scripts/download_subset.sh 50       # first 50 slices = 50,000 playlists (~1.6 GB)
#
# If a file is not found, check the real paths inside the dataset with:
#   kaggle datasets files himanshuwagh/spotify-million --page-size 50
# and adapt PREFIX below.
set -euo pipefail
N=${1:-20}
DATASET="himanshuwagh/spotify-million"
PREFIX="data"   # folder of the slices inside the Kaggle dataset (check with the command above)
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST"

for ((i=0; i<N; i++)); do
  START=$((i*1000)); END=$((START+999))
  NAME="mpd.slice.${START}-${END}.json"
  if [[ -f "$DEST/$NAME" ]]; then echo "skip $NAME"; continue; fi
  echo "download $NAME"
  kaggle datasets download -d "$DATASET" -f "$PREFIX/$NAME" -p "$DEST" --quiet
  # Kaggle sometimes zips single files
  if [[ -f "$DEST/$NAME.zip" ]]; then unzip -q -o "$DEST/$NAME.zip" -d "$DEST" && rm "$DEST/$NAME.zip"; fi
done
echo "OK: $(ls "$DEST"/mpd.slice.*.json | wc -l) slice(s) in $DEST"
