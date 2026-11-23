import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from backtest import main, TEST; from simulate import simulate_season, tune_sigma; import metrics as M
out, preds, df, hp = main()
SIG = tune_sigma(df, hp["HL"], hp["REG"]); print("sigma =", SIG)
sims = [simulate_season(df, s, hp["HL"], hp["REG"], SIG) for s in TEST]
ins, n = sum(x["inside80"] for x in sims), sum(x["n"] for x in sims)
summ = dict(sigma=SIG, validation_seasons=[2015, 2016, 2017, 2018, 2019, 2021], per_season=sims, inside80=ins, team_seasons=n, coverage80=ins / n,
            mae_dc=float(np.mean([x["mae_dc"] for x in sims])), mae_pace=float(np.mean([x["mae_pace"] for x in sims])))
json.dump(summ, open("results/simulation.json", "w"), indent=2); print(json.dumps(summ, indent=1))
S, y = df.season.values, df.y.values; te = np.isin(S, TEST); yt = y[te]
pri = preds["priors"].copy(); pri = np.where(np.isnan(pri), 0, pri)
names = ["priors", "dixon_coles", "lgbm_stack_cal", "ensemble3", "elo_logit"]
labels = ["Base rates", "Dixon-Coles", "LightGBM stack", "Ensemble (3)", "Elo + logistic"]
rng = np.random.default_rng(0); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for i, (nm, lb) in enumerate(zip(names, labels)):
    e = M.rps_each(preds[nm][te], yt); bs = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(1000)]
    ax[0].errorbar(e.mean(), i, xerr=[[e.mean() - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - e.mean()]], fmt="o", color="black", capsize=3)
ax[0].set_yticks(range(len(labels))); ax[0].set_yticklabels(labels); ax[0].set_xlabel("RPS (lower is better), 95% bootstrap CI"); ax[0].set_title(f"{te.sum()} held-out matches, 3 seasons")
P = preds["ensemble3"][te][:, 0]; o = np.argsort(P); ch = np.array_split(o, 10)
ax[1].plot([0.1, 0.8], [0.1, 0.8], "--", color="grey"); ax[1].plot([P[c].mean() for c in ch], [(yt[c] == 0).mean() for c in ch], "o-", color="black")
ax[1].set_xlabel("Predicted P(home win)"); ax[1].set_ylabel("Observed frequency"); ax[1].set_title("Calibration, ensemble (deciles)")
plt.tight_layout(); plt.savefig("results/summary.png", dpi=140)
