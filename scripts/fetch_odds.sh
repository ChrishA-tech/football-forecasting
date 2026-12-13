#!/usr/bin/env bash
# Downloads the three test-season E0 files (with bookmaker odds) from football-data.co.uk into data/odds/. Run on your own machine.
set -euo pipefail
mkdir -p data/odds
for s in 2223 2324 2425; do
  curl -fsSL "https://www.football-data.co.uk/mmz4281/$s/E0.csv" -o "data/odds/E0_$s.csv"
done
ls -l data/odds
