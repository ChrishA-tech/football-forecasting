"""Usage: python scripts/run_market.py [--kelly]
Needs football-data.co.uk E0 files for 2022/23, 2023/24 and 2024/25 in data/odds/ (run scripts/fetch_odds.sh). Compares model RPS with
the Bet365 closing-style implied probabilities on the same matches. --kelly adds a staking simulation: treat it as a diagnostic only,
it is not evidence of a profitable strategy."""
import sys, glob, json, pandas as pd
sys.path.insert(0, "src")
from market import compare_to_market, implied, kelly_backtest
pred = pd.read_csv("results/test_predictions.csv", parse_dates=["Date"])
files = sorted(glob.glob("data/odds/*.csv"))
if not files: raise SystemExit("No files in data/odds/. Run scripts/fetch_odds.sh first.")
raw = pd.concat([pd.read_csv(f, encoding="latin-1") for f in files]); raw["Date"] = pd.to_datetime(raw["Date"], dayfirst=True)
res = compare_to_market(pred, raw); json.dump(res, open("results/market.json", "w"), indent=2); print(json.dumps(res, indent=1))
if "--kelly" in sys.argv:
    m = pred.merge(raw[["Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]], on=["Date", "HomeTeam", "AwayTeam"]).dropna()
    odds = m[["B365H", "B365D", "B365A"]].values
    for name in ["elo_logit", "dixon_coles", "ensemble3"]:
        print(name, kelly_backtest(m[[f"p_{name}_{c}" for c in "HDA"]].values, odds, m.y.values.astype(int)))
