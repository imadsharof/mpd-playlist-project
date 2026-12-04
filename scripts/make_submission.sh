#!/usr/bin/env bash
# Build the single zip for UV: report.pdf + documented code (no data).
set -euo pipefail
cd "$(dirname "$0")/.."
test -f report/report.pdf || { echo "report/report.pdf missing"; exit 1; }
OUT="INFO-H600_group_project.zip"
git archive --format=zip -o "$OUT" HEAD
zip -q "$OUT" report/report.pdf
echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
