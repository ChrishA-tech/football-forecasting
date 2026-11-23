"""Leak-free pre-match features: rolling team form (last N matches, shifted so the current match is excluded),
rest days, plus Elo and Dixon-Coles outputs attached by the backtest."""
import numpy as np, pandas as pd
def team_form(df, n=5):
    h = pd.DataFrame(dict(mid=df.mid, team=df.HomeTeam, date=df.Date, gf=df.FTHG, ga=df.FTAG, sot=df.HST, sota=df.AST,
                          sh=df.HS, sha=df.AS, cor=df.HC, pts=np.where(df.FTHG > df.FTAG, 3, np.where(df.FTHG == df.FTAG, 1, 0)), side="h"))
    a = pd.DataFrame(dict(mid=df.mid, team=df.AwayTeam, date=df.Date, gf=df.FTAG, ga=df.FTHG, sot=df.AST, sota=df.HST,
                          sh=df.AS, sha=df.HS, cor=df.AC, pts=np.where(df.FTAG > df.FTHG, 3, np.where(df.FTHG == df.FTAG, 1, 0)), side="a"))
    L = pd.concat([h, a]).sort_values(["team", "date", "mid"]).reset_index(drop=True)
    g = L.groupby("team")
    for c in ["gf", "ga", "sot", "sota", "sh", "sha", "cor", "pts"]:
        L[f"f_{c}"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
    L["rest"] = g["date"].diff().dt.days.clip(upper=14)
    feats = [c for c in L.columns if c.startswith("f_")] + ["rest"]
    H = L[L.side == "h"].set_index("mid")[feats].add_prefix("h_"); A = L[L.side == "a"].set_index("mid")[feats].add_prefix("a_")
    out = H.join(A)
    for c in ["f_gf", "f_ga", "f_sot", "f_pts"]:
        out[f"d_{c}"] = out[f"h_{c}"] - out[f"a_{c}"]
    return out.loc[df.mid.values].reset_index(drop=True)
