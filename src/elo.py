"""Margin-aware Elo with home advantage and between-season regression. Records PRE-match ratings (no leakage)."""
import numpy as np
def run_elo(df, k=20.0, ha=65.0, regress=0.25, init=1500.0, new_team=1450.0):
    r, last, eh, ea = {}, None, np.empty(len(df)), np.empty(len(df))
    first = df["season"].min()
    for i, row in enumerate(df.itertuples(index=False)):
        if row.season != last:
            if last is not None:
                for t in r: r[t] = (1 - regress) * r[t] + regress * init
            last = row.season
        rh = r.setdefault(row.HomeTeam, init if last == first else new_team)
        ra = r.setdefault(row.AwayTeam, init if last == first else new_team)
        eh[i], ea[i] = rh, ra
        e = 1 / (1 + 10 ** (-(rh + ha - ra) / 400))
        s = 1.0 if row.FTHG > row.FTAG else 0.5 if row.FTHG == row.FTAG else 0.0
        d = k * (np.log(abs(row.FTHG - row.FTAG) + 1) + 1) * (s - e)
        r[row.HomeTeam], r[row.AwayTeam] = rh + d, ra - d
    return eh, ea
