"""Usage: python scripts/run_market.py  (needs football-data.co.uk E0 files in data/odds/, with B365H/B365D/B365A)."""
import sys, glob, pandas as pd, numpy as np
sys.path.insert(0, "src")
from market import implied, kelly_backtest; import metrics as M
pred = pd.read_csv("results/test_predictions.csv", parse_dates=["Date"])
raw = pd.concat([pd.read_csv(f, encoding="latin-1") for f in sorted(glob.glob("data/odds/*.csv"))])
raw["Date"] = pd.to_datetime(raw["Date"], dayfirst=True)
m = pred.merge(raw[["Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]], on=["Date", "HomeTeam", "AwayTeam"]).dropna()
y = m.y.values; odds = m[["B365H", "B365D", "B365A"]].values; mk = implied(*odds.T)
for name in ["elo_logit", "dixon_coles", "lgbm_stack_cal", "ensemble3"]:
    P = m[[f"p_{name}_{c}" for c in "HDA"]].values
    print(name, "RPS", round(M.rps(P, y), 4), "| market RPS", round(M.rps(mk, y), 4), "|", kelly_backtest(P, odds, y))
