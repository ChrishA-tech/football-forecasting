# football-forecasting: probabilistic Premier League match forecasting (Elo, Dixon-Coles, LightGBM, Monte Carlo)

Real data: 15 seasons of English Premier League results and match statistics (2010/11 to 2024/25, 5,700 matches), from the open
`datasets/football-datasets` mirror of football-data.co.uk (public domain). **Bookmaker odds are NOT in this mirror, so nothing here is
benchmarked against the betting market and no profit or ROI is claimed.** `src/market.py` + `scripts/run_market.py` add that comparison (model RPS minus market RPS, paired bootstrap CI). Run `scripts/fetch_odds.sh` on your own machine to download the three test-season files with odds, then `python scripts/run_market.py`. **This comparison has not been run on real odds yet**; the code is tested on synthetic fixtures only.

## Method
- **Leak-free walk-forward:** test seasons 2022/23, 2023/24, 2024/25 (1,140 matches). Every feature is computed from matches strictly before the
  one being predicted (tests assert this). Hyper-parameters tuned on 2019-2021 only.
- **Models:** base rates; margin-aware Elo + logistic (with a draw term); time-decayed Dixon-Coles (analytic-gradient fit, refit every 10 matches);
  multinomial-logistic blend; LightGBM stack on Elo, Dixon-Coles outputs, rolling form, shots, corners and rest days (early stopping + temperature
  scaling on the prior season); a 3-model average.
- **Metric:** Ranked Probability Score (RPS, primary, respects H<D<A ordering), plus log loss, Brier, accuracy and calibration error; paired bootstrap CIs.

## Results (1,140 held-out matches)
| Model | RPS | Log loss | Accuracy |
|---|---|---|---|
| Base rates | 0.2326 | 1.062 | 45.1% |
| Dixon-Coles | 0.2034 | 0.978 | 53.1% |
| LightGBM stack (calibrated) | 0.2019 | 0.980 | 54.4% |
| Ensemble of 3 | 0.2004 | 0.971 | 54.3% |
| **Elo + logistic (K=8, HA=40)** | **0.1996** | **0.969** | 54.8% |

- Every model beats base rates (ensemble: RPS -0.0322, 95% CI -0.0398 to -0.0241).
- **Negative result:** nothing significantly beats the tuned Elo. Dixon-Coles is worse (+0.0037, CI +0.0007 to +0.0065); the LightGBM stack is not
  distinguishable (+0.0022, CI -0.0006 to +0.0051); the ensemble is not distinguishable (+0.0007, CI -0.0010 to +0.0024). The ensemble does improve on Dixon-Coles (-0.0030, CI -0.0046 to -0.0014).
- Goals markets from Dixon-Coles: over/under 2.5 Brier skill vs base rate +1.2%; both-teams-to-score +0.04% (essentially none).
- **Mid-season Monte Carlo** (fit before matchweek 20, simulate the 190 remaining fixtures x 4,000 runs, team-strength uncertainty sigma=0.1 tuned on
  2015-2019 and 2021): MAE of final points 5.4 vs 6.0 for pace extrapolation; the 80% intervals contained 42 of 60 actual team-season totals (70%),
  so they remain too narrow. Eventual champions got 68%, 51% and 82% title probability at the halfway point.
- **Interval calibration (negative result):** I tried a split-conformal half-width fitted on the same earlier seasons (2015-2019 and 2021), then measured coverage on 2022-2024 only. It gave a half-width of 7.75 points and covered 40 of 60 team-seasons (66.7%), against 42 of 60 (70%) for the Monte Carlo intervals, at similar mean widths (15.5 vs 14.9 points). Neither reaches 80%. Coverage varies a lot by season (60% to 95% across the nine seasons I checked, 20 teams each), so 60 test team-seasons carry about +/-5 percentage points of sampling noise and the 2024 season had the largest errors (MAE 6.3 points). I did not tune anything on the test seasons, so the intervals should still be treated as too narrow. Reproduce with `python scripts/run_conformal.py` (results/conformal.json).

## Run
```bash
pip install -r requirements.txt
python -m pytest -q tests          # 5 tests incl. no-leakage and parameter-recovery checks
python src/report.py               # backtest + simulation + results/ (about 1 minute)
```

## Data source and retrieval

- Source: bundled historical CSV files in `data/raw/` (`e0_1011.csv` to `e0_2425.csv`), described above as the open `datasets/football-datasets` mirror of football-data.co.uk. The main pipeline reads these local files only; it does not fetch live data at run time, and the repository does not record the original retrieval date, so treat the files as a fixed historical snapshot covering 2010/11 to 2024/25.
- Optional odds: `scripts/fetch_odds.sh` downloads the 2022/23, 2023/24 and 2024/25 E0 files from `https://www.football-data.co.uk/mmz4281/<season>/E0.csv` into `data/odds/` with `curl -fsSL`. Record the date you run it alongside any market comparison you publish. That comparison has not been run on real odds yet; market code is tested on synthetic fixtures only.

## Error handling

- `src/data.py` selects a fixed column list, so a source file missing one of those columns fails loudly instead of silently dropping it, and an assertion stops the load if any selected value is missing.
- `scripts/run_market.py` exits with a clear message when `data/odds/` is empty, and `src/market.py` raises `ValueError` when fewer than 90 percent of test matches join to odds, which guards against team-name or date mismatches producing a partial benchmark.
- `scripts/fetch_odds.sh` uses `set -euo pipefail` and `curl -f`, so a failed download stops the script rather than leaving a partial file to be read as data.

## Error analysis and limitations

- The strongest held-out result is the simple Elo plus logistic model (RPS 0.1996); Dixon-Coles, the LightGBM stack and the ensemble do not significantly beat it, so added complexity is not justified by these results.
- Season-total intervals are too narrow: the Monte Carlo 80 percent intervals covered 42 of 60 team-seasons (70 percent) and the split-conformal variant covered 40 of 60 (66.7 percent). Do not present either as calibrated 80 percent intervals.
- There is no bookmaker-market benchmark and no profit or ROI claim. Inputs are results and basic match statistics only - no lineups, injuries, expected goals or in-play information - and promoted or relegated squads are handled only through the same rolling features as every other team.
- Coverage is not measured; CI runs the pytest suite in `tests/` (see Run above).
