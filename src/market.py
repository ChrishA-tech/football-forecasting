"""Optional market comparison. football-data.co.uk files carry bookmaker odds (B365H/B365D/B365A etc.); the open
mirror used for the main backtest has them stripped, so this module is NOT run on real odds in this repo.
Download E0.csv files from football-data.co.uk into data/odds/ and run scripts/run_market.py to use it."""
import numpy as np, pandas as pd
def implied(oh, od, oa):
    """Proportional margin removal: fair probabilities from decimal odds."""
    q = 1 / np.c_[oh, od, oa]; return q / q.sum(1, keepdims=True)
def kelly_backtest(P, odds, y, frac=0.25, edge=0.03, cap=0.05):
    """Fractional-Kelly betting on the single best-edge outcome per match. P: model probs (n,3); odds: decimal odds (n,3)."""
    bank, curve, bets, wins = 1.0, [1.0], 0, 0; staked = 0.0
    for p, o, r in zip(P, odds, y):
        e = p * o - 1; k = int(e.argmax())
        if e[k] > edge:
            f = min(cap, frac * e[k] / (o[k] - 1)); stake = bank * f; staked += stake; bets += 1
            win = (r == k); wins += win; bank += stake * (o[k] - 1) if win else -stake
        curve.append(bank)
    c = np.array(curve); dd = float((1 - c / np.maximum.accumulate(c)).max())
    return dict(bets=bets, hit_rate=wins / max(bets, 1), final_bankroll=float(bank), yield_on_stake=float((bank - 1) / staked) if staked else 0.0, max_drawdown=dd)

def compare_to_market(pred, odds, models=("elo_logit", "dixon_coles", "lgbm_stack_cal", "ensemble3"), n_boot=2000, seed=0):
    """RPS of each model vs the bookmaker's margin-removed implied probabilities on the SAME matches, with a paired bootstrap CI of
    (model RPS - market RPS). pred: test_predictions.csv frame; odds: frame with Date, HomeTeam, AwayTeam, B365H, B365D, B365A."""
    import metrics as M
    m = pred.merge(odds[["Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]], on=["Date", "HomeTeam", "AwayTeam"]).dropna()
    if len(m) < 0.9 * len(pred): raise ValueError(f"Only {len(m)} of {len(pred)} test matches have odds; check team names and dates")
    y = m.y.values.astype(int); mk = implied(m.B365H.values, m.B365D.values, m.B365A.values); em = M.rps_each(mk, y)
    out = {"n_matches": int(len(m)), "market_rps": float(em.mean())}
    for name in models:
        P = m[[f"p_{name}_{c}" for c in "HDA"]].values; e = M.rps_each(P, y)
        d, lo, hi = M.paired_boot(e, em, n=n_boot, seed=seed)
        out[name] = dict(rps=float(e.mean()), minus_market=d, ci95=[lo, hi])
    return out
