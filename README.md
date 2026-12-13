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
