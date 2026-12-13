"""Mid-season Monte Carlo. Fit Dixon-Coles on matches before matchweek 20 and simulate the 190 remaining fixtures,
drawing a random team-strength perturbation (sd=sigma) per simulation to carry parameter uncertainty. Checks whether
actual final points fall inside the 10-90% interval. sigma is tuned on 2019-2021 only."""
import numpy as np, pandas as pd
from dixon_coles import DixonColes

def pts(hg, ag): return np.where(hg > ag, 3, np.where(hg == ag, 1, 0)), np.where(ag > hg, 3, np.where(hg == ag, 1, 0))

def simulate_season(df, season, hl, reg, sigma, k_played=190, n_sims=4000, seed=0, arrays=False):
    d = df[df.season == season].sort_values(["Date", "mid"]).reset_index(drop=True)
    played, rem = d.iloc[:k_played], d.iloc[k_played:]
    teams = sorted(set(d.HomeTeam) | set(d.AwayTeam)); ti = {t: i for i, t in enumerate(teams)}; T = len(teams)
    hi, ai = rem.HomeTeam.map(ti).values, rem.AwayTeam.map(ti).values
    p0, g0 = np.zeros(T), np.zeros(T); ph, pa = pts(played.FTHG.values, played.FTAG.values)
    np.add.at(p0, played.HomeTeam.map(ti).values, ph); np.add.at(p0, played.AwayTeam.map(ti).values, pa)
    np.add.at(g0, played.HomeTeam.map(ti).values, 1); np.add.at(g0, played.AwayTeam.map(ti).values, 1)
    m = DixonColes(hl, reg).fit(df, rem.Date.iloc[0]); lh, la = m._lam(rem.HomeTeam, rem.AwayTeam)
    rng = np.random.default_rng(seed); ea, ed = rng.normal(0, sigma, (n_sims, T)), rng.normal(0, sigma, (n_sims, T))
    hg = rng.poisson(lh[None, :] * np.exp(ea[:, hi] - ed[:, ai])); ag = rng.poisson(la[None, :] * np.exp(ea[:, ai] - ed[:, hi]))
    a, b = pts(hg, ag); Hm, Am = np.eye(T)[hi], np.eye(T)[ai]
    sim = p0[None, :] + a @ Hm + b @ Am
    fa, fb = pts(d.FTHG.values, d.FTAG.values); actual = np.zeros(T)
    np.add.at(actual, d.HomeTeam.map(ti).values, fa); np.add.at(actual, d.AwayTeam.map(ti).values, fb)
    lo, up, mean = np.percentile(sim, 10, 0), np.percentile(sim, 90, 0), sim.mean(0); pace = p0 / g0 * 38
    champ = int(actual.argmax()); noisy = sim + rng.random(sim.shape) * 1e-3
    out = dict(season=int(season), inside80=int(((actual >= lo) & (actual <= up)).sum()), n=T,
               mae_dc=float(np.abs(mean - actual).mean()), mae_pace=float(np.abs(pace - actual).mean()),
               champion=teams[champ], p_champion=float((noisy.argmax(1) == champ).mean()))
    if arrays: out.update(mean=mean, actual=actual, width=float((up - lo).mean()))
    return out

def conformal_q(residuals, level=0.8):
    """Split-conformal half-width: the ceil((n+1)*level)-th smallest absolute residual (finite-sample correction)."""
    r = np.sort(np.abs(np.asarray(residuals, float))); k = int(np.ceil((len(r) + 1) * level))
    return float(r[min(k, len(r)) - 1])

def conformal_coverage(df, hl, reg, sigma, cal_seasons, test_seasons, level=0.8, **kw):
    """Calibrate interval half-width on EARLIER seasons only, then measure coverage on the test seasons."""
    cal = [simulate_season(df, s, hl, reg, sigma, arrays=True, **kw) for s in cal_seasons]
    q = conformal_q(np.concatenate([c["actual"] - c["mean"] for c in cal]), level)
    tst = [simulate_season(df, s, hl, reg, sigma, arrays=True, **kw) for s in test_seasons]
    inside = sum(int((np.abs(t["actual"] - t["mean"]) <= q).sum()) for t in tst); n = sum(t["n"] for t in tst)
    mc_inside, mc_w = sum(t["inside80"] for t in tst), float(np.mean([t["width"] for t in tst]))
    return dict(level=level, half_width_points=q, calibration_seasons=list(cal_seasons), test_seasons=list(test_seasons),
                conformal_inside=inside, team_seasons=n, conformal_coverage=inside / n, conformal_mean_width=2 * q,
                monte_carlo_inside=mc_inside, monte_carlo_coverage=mc_inside / n, monte_carlo_mean_width=mc_w)

def tune_sigma(df, hl, reg, seasons=(2015, 2016, 2017, 2018, 2019, 2021), grid=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3)):
    best = None
    for s in grid:
        r = [simulate_season(df, x, hl, reg, s) for x in seasons]; cov = sum(i["inside80"] for i in r) / sum(i["n"] for i in r)
        print("sigma", s, "val coverage", round(cov, 3)); best = min(best or (9, s), (abs(cov - 0.8), s))
    return best[1]
