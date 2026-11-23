"""Walk-forward backtest on 3 held-out seasons (2022/23, 2023/24, 2024/25). All hyper-parameters are tuned on
2019-2021 only. Metrics: RPS (primary), log loss, Brier, accuracy, calibration error, paired-bootstrap CIs."""
import os, sys, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from data import load; from elo import run_elo; from dixon_coles import walk_forward
from features import team_form; import metrics as M

TEST = [2022, 2023, 2024]; START = 2011
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def main(out="results"):
    os.makedirs(out, exist_ok=True); df = load(); y = df.y.values; S = df.season.values
    # ---- tune Elo K and DC (halflife, reg) on validation seasons 2019-2021 (models trained/evaluated only before 2022)
    best = None
    for k in (5, 8, 10, 14, 20):
        for ha in (40, 65, 90):
            eh, ea = run_elo(df, k=k, ha=ha); d = (eh - ea)[:, None] / 100; X = np.c_[d, np.abs(d)]
            tr, va = (S < 2019), (S >= 2019) & (S <= 2021)
            lr = LogisticRegression(C=10).fit(X[tr], y[tr]); ll = M.logloss(lr.predict_proba(X[va]), y[va])
            best = min(best or (9, k, ha), (ll, k, ha))
    _, K, HA = best; print("Elo K =", K, "HA =", HA, "val logloss", round(best[0], 4))
    bestdc = None
    for hl in (180, 365, 730):
        for reg in (0.5, 2.0):
            P, *_ = walk_forward(df[S <= 2021].reset_index(drop=True), 2019, hl, reg)
            v = (df[S <= 2021].season.values >= 2019); ll = M.logloss(P[v], y[S <= 2021][v])
            bestdc = min(bestdc or (9, hl, reg), (ll, hl, reg))
    _, HL, REG = bestdc; print("DC halflife", HL, "reg", REG, "val logloss", round(bestdc[0], 4))
    # ---- features
    eh, ea = run_elo(df, k=K, ha=HA); P, lh, la, o25, bt = walk_forward(df, START, HL, REG)
    F = team_form(df); F["elo_h"], F["elo_a"], F["elo_d"] = eh, ea, eh - ea
    F["dc_pH"], F["dc_pD"], F["dc_pA"], F["dc_lh"], F["dc_la"] = P[:, 0], P[:, 1], P[:, 2], lh, la
    F["dc_lr_h"], F["dc_lr_a"] = np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])
    cols = list(F.columns); blend_cols = ["dc_lr_h", "dc_lr_a", "elo_d"]
    keep = S >= START; res, rows = {}, []
    preds = {m: np.full((len(df), 3), np.nan) for m in ["priors", "elo_logit", "dixon_coles", "blend_lr", "lgbm_stack", "lgbm_stack_cal", "dc+lgbm", "ensemble3"]}
    for s in TEST:
        te = S == s; va = S == s - 1; tr = keep & (S < s - 1)
        pri = np.bincount(y[S < s], minlength=3) / (S < s).sum(); preds["priors"][te] = pri
        de = (F.elo_d.values / 100)[:, None]; Xe = np.c_[de, np.abs(de)]; lr = LogisticRegression(C=10).fit(Xe[S < s], y[S < s]); preds["elo_logit"][te] = lr.predict_proba(Xe[te])
        preds["dixon_coles"][te] = P[te]
        Xb = F[blend_cols].values; mu, sd = Xb[tr].mean(0), Xb[tr].std(0)
        lb = LogisticRegression(C=1.0).fit((Xb[tr] - mu) / sd, y[tr]); preds["blend_lr"][te] = lb.predict_proba((Xb[te] - mu) / sd)
        prm = dict(objective="multiclass", num_class=3, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=60,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_estimators=1500, verbose=-1, random_state=7)
        g = lgb.LGBMClassifier(**prm).fit(F[cols][tr], y[tr], eval_set=[(F[cols][va], y[va])],
                                          callbacks=[lgb.early_stopping(60, verbose=False)])
        pv = g.predict_proba(F[cols][va]); pt = g.predict_proba(F[cols][te]); preds["lgbm_stack"][te] = pt
        lgv, lgt = np.log(pv), np.log(pt)                                    # temperature scaling fitted on the validation season
        T = minimize_scalar(lambda t: M.logloss(softmax(lgv / t), y[va]), bounds=(0.5, 3), method="bounded").x
        preds["lgbm_stack_cal"][te] = softmax(lgt / T); preds["dc+lgbm"][te] = 0.5 * P[te] + 0.5 * softmax(lgt / T)
        preds["ensemble3"][te] = (preds["elo_logit"][te] + P[te] + softmax(lgt / T)) / 3
        print(s, "lgbm best_iter", g.best_iteration_, "T", round(T, 3))
    te_all = np.isin(S, TEST); yt = y[te_all]
    tab, per = {}, {}
    for m, p in preds.items():
        p = p.copy(); 
        if m == "priors": p = np.where(np.isnan(p), 0, p)
        pm = p[te_all]; per[m] = M.rps_each(pm, yt)
        tab[m] = dict(rps=M.rps(pm, yt), logloss=M.logloss(pm, yt), brier=M.brier(pm, yt), acc=M.acc(pm, yt), ece=M.ece(pm, yt))
    cmp = {}
    for a, b in [("dixon_coles", "priors"), ("lgbm_stack_cal", "priors"), ("lgbm_stack_cal", "dixon_coles"), ("dc+lgbm", "dixon_coles"), ("blend_lr", "dixon_coles"), ("dixon_coles", "elo_logit"), ("lgbm_stack_cal", "elo_logit"), ("ensemble3", "elo_logit"), ("ensemble3", "dixon_coles"), ("ensemble3", "priors")]:
        d, lo, hi = M.paired_boot(per[a], per[b]); cmp[f"{a}_minus_{b}"] = dict(delta_rps=d, ci95=[lo, hi])
    # goals markets (DC) vs constant base rate
    mk = {}
    for name, p, tgt in [("over25", o25, (df.FTHG + df.FTAG > 2).astype(int).values), ("btts", bt, ((df.FTHG > 0) & (df.FTAG > 0)).astype(int).values)]:
        br = np.mean([tgt[S < s].mean() for s in TEST for _ in [0]]); base = np.concatenate([np.full((S == s).sum(), tgt[S < s].mean()) for s in TEST])
        pm, tm = p[te_all], tgt[te_all]; bs, bb = ((pm - tm) ** 2).mean(), ((base - tm) ** 2).mean()
        mk[name] = dict(brier_model=float(bs), brier_base_rate=float(bb), skill=float(1 - bs / bb))
    out_json = dict(n_test=int(te_all.sum()), seasons=TEST, elo_K=K, elo_HA=HA, dc_halflife=HL, dc_reg=REG, table=tab, comparisons=cmp, goal_markets=mk)
    json.dump(out_json, open(f"{out}/results.json", "w"), indent=2)
    pd.DataFrame({"Date": df.Date, "HomeTeam": df.HomeTeam, "AwayTeam": df.AwayTeam, "y": y, "season": S,
                  **{f"p_{m}_{c}": preds[m][:, i] for m in ["elo_logit", "dixon_coles", "lgbm_stack_cal", "ensemble3"] for i, c in enumerate("HDA")}}
                 )[te_all].to_csv(f"{out}/test_predictions.csv", index=False)
    pd.DataFrame(tab).T.round(4).to_csv(f"{out}/metrics_table.csv")
    print(pd.DataFrame(tab).T.round(4)); print(json.dumps(cmp, indent=1)); print(json.dumps(mk, indent=1))
    return out_json, preds, df, dict(HL=HL, REG=REG)

if __name__ == "__main__": main()
