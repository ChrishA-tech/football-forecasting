"""Time-decayed Dixon-Coles goal model. Poisson part fitted with an analytic gradient (L-BFGS); the
low-score dependence parameter rho is then estimated by 1-D likelihood maximisation."""
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
G = 10  # max goals in the score matrix

def _tau(x, y, lh, la, rho):
    t = np.ones_like(lh)
    m = (x == 0) & (y == 0); t[m] = 1 - lh[m] * la[m] * rho
    m = (x == 0) & (y == 1); t[m] = 1 + lh[m] * rho
    m = (x == 1) & (y == 0); t[m] = 1 + la[m] * rho
    m = (x == 1) & (y == 1); t[m] = 1 - rho
    return t

class DixonColes:
    def __init__(self, halflife=365.0, reg=1.0, window_days=1600):
        self.halflife, self.reg, self.window = halflife, reg, window_days
    def fit(self, df, asof):
        d = df[(df["Date"] < asof) & (df["Date"] >= asof - pd.Timedelta(days=self.window))]
        self.teams = sorted(set(d.HomeTeam) | set(d.AwayTeam)); ix = {t: i for i, t in enumerate(self.teams)}
        T = len(self.teams); h = d.HomeTeam.map(ix).values; a = d.AwayTeam.map(ix).values
        x, y = d.FTHG.values.astype(float), d.FTAG.values.astype(float)
        w = 0.5 ** ((asof - d["Date"]).dt.days.values / self.halflife)
        reg = self.reg
        def f(p):
            at, de, mu, g = p[:T], p[T:2 * T], p[2 * T], p[2 * T + 1]
            lh, la = np.exp(mu + g + at[h] - de[a]), np.exp(mu + at[a] - de[h])
            ll = (w * (x * np.log(lh) - lh + y * np.log(la) - la)).sum()
            rh, ra = w * (x - lh), w * (y - la)
            gat = np.bincount(h, rh, T) + np.bincount(a, ra, T)
            gde = -np.bincount(a, rh, T) - np.bincount(h, ra, T)
            gr = np.concatenate([gat - 2 * reg * at, gde - 2 * reg * de, [rh.sum() + ra.sum(), rh.sum()]])
            return -(ll - reg * ((at ** 2).sum() + (de ** 2).sum())), -gr
        p0 = np.zeros(2 * T + 2); p0[2 * T] = 0.2
        r = minimize(f, p0, jac=True, method="L-BFGS-B")
        p = r.x; self.att, self.dfn, self.mu, self.gam = p[:T], p[T:2 * T], p[2 * T], p[2 * T + 1]
        lh, la = np.exp(self.mu + self.gam + self.att[h] - self.dfn[a]), np.exp(self.mu + self.att[a] - self.dfn[h])
        nl = lambda rho: -(w * np.log(np.clip(_tau(x, y, lh, la, rho), 1e-9, None))).sum()
        self.rho = float(minimize_scalar(nl, bounds=(-0.3, 0.3), method="bounded").x)
        self.ix = ix; return self
    def _lam(self, home, away):
        g = lambda t, arr: np.array([arr[self.ix[x]] if x in self.ix else 0.0 for x in t])
        h, a = list(home), list(away)
        return (np.exp(self.mu + self.gam + g(h, self.att) - g(a, self.dfn)), np.exp(self.mu + g(a, self.att) - g(h, self.dfn)))
    def score_matrices(self, home, away):
        lh, la = self._lam(home, away); k = np.arange(G + 1)
        M = poisson.pmf(k[None, :, None], lh[:, None, None]) * poisson.pmf(k[None, None, :], la[:, None, None])
        M[:, 0, 0] *= 1 - lh * la * self.rho; M[:, 0, 1] *= 1 + lh * self.rho
        M[:, 1, 0] *= 1 + la * self.rho; M[:, 1, 1] *= 1 - self.rho
        return M / M.sum((1, 2), keepdims=True), lh, la
    def predict(self, home, away):
        M, lh, la = self.score_matrices(home, away)
        iu, il = np.triu_indices(G + 1, 1), np.tril_indices(G + 1, -1)
        pH = M[:, il[0], il[1]].sum(1); pA = M[:, iu[0], iu[1]].sum(1); pD = np.trace(M, axis1=1, axis2=2)
        tot = np.add.outer(np.arange(G + 1), np.arange(G + 1))
        return dict(P=np.c_[pH, pD, pA], lh=lh, la=la, over25=M[:, tot > 2].sum(1), btts=M[:, 1:, 1:].sum((1, 2)))

def walk_forward(df, start_season, halflife, reg, block=10):
    """Out-of-sample DC predictions for every match from start_season on: refit every `block` matches
    using only matches strictly before the block's first date."""
    idx = np.where(df["season"].values >= start_season)[0]
    P, lh, la, o25, bt = (np.full((len(df), 3), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan),
                          np.full(len(df), np.nan), np.full(len(df), np.nan))
    for s in range(0, len(idx), block):
        b = idx[s:s + block]; asof = df["Date"].iloc[b[0]]
        m = DixonColes(halflife, reg).fit(df, asof); r = m.predict(df["HomeTeam"].iloc[b], df["AwayTeam"].iloc[b])
        P[b], lh[b], la[b], o25[b], bt[b] = r["P"], r["lh"], r["la"], r["over25"], r["btts"]
    return P, lh, la, o25, bt
