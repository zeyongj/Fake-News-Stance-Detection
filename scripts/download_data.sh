#!/usr/bin/env bash
# Fetch the public FNC-1 data (not redistributed in this repository).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -f data/fnc-1/train_stances.csv ]; then
  mkdir -p data
  git clone --depth 1 https://github.com/FakeNewsChallenge/fnc-1.git data/fnc-1
fi
echo "FNC-1 data in data/fnc-1"

# ARC (Hanselowski et al., 2018), used only for the cross-dataset test.  Fetched from the UKP
# repository at a pinned commit (about 7 MB, sparse checkout of one folder).
PYTHONPATH=src python3 -c "from fncr.data import ensure_arc; ensure_arc()"
echo "ARC data in data/arc"
