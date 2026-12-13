import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import metrics as M
from data import load; from elo import run_elo; from features import team_form
from dixon_coles import DixonColes; from market import implied, kelly_backtest, compare_to_market; from simulate import conformal_q

def test_rps_properties():
    y = np.array([0, 1, 2])
    assert M.rps(np.eye(3), y) == 0.0                                   # perfect forecast
    assert M.rps(np.array([[0, 0, 1.0]]), np.array([0])) == 1.0          # worst case: predicted away win, home won
    far, near = np.array([[0, 0, 1.0]]), np.array([[0, 1.0, 0]])
    assert M.rps(far, np.array([0])) > M.rps(near, np.array([0]))      # RPS respects the ordering H<D<A

def test_data_real_and_clean():
    df = load(); assert len(df) == 15 * 380 and df.season.nunique() == 15 and df.Date.is_monotonic_increasing
    assert set(df.FTR) == {"H", "D", "A"} and (df[["FTHG", "FTAG"]] >= 0).all().all()

def test_no_leakage_in_elo_and_form():
    df = load().iloc[:1500].copy(); i = 1200
    eh0, ea0 = run_elo(df); f0 = team_form(df)
    d2 = df.copy(); d2.loc[i, ["FTHG", "FTAG", "HST", "AST", "HS", "AS", "HC", "AC"]] = [9, 0, 20, 0, 30, 0, 15, 0]  # change THIS match
    eh1, ea1 = run_elo(d2); f1 = team_form(d2)
    assert eh0[i] == eh1[i] and ea0[i] == ea1[i]                         # pre-match Elo ignores the match's own result
    pd.testing.assert_series_equal(f0.iloc[i], f1.iloc[i])               # pre-match form ignores the match's own stats
    later = np.where((df.HomeTeam.values == df.HomeTeam.iloc[i]) & (np.arange(len(df)) > i))[0][0]
    assert eh0[later] != eh1[later]                                      # but LATER matches of that team do see the new result

def test_dixon_coles_probabilities_and_recovery():
    rng = np.random.default_rng(1); T = 6; att = rng.normal(0, .3, T); de = rng.normal(0, .3, T); rows = []
    for k in range(3000):
        h, a = rng.choice(T, 2, replace=False)
        rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=k // 4), f"T{h}", f"T{a}",
                     rng.poisson(np.exp(.1 + .25 + att[h] - de[a])), rng.poisson(np.exp(.1 + att[a] - de[h]))))
    d = pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    m = DixonColes(halflife=1e6, reg=0.01).fit(d, d.Date.max() + pd.Timedelta(days=1))
    est = m.att - m.dfn; true = np.array([att[int(t[1:])] - de[int(t[1:])] for t in m.teams])
    assert np.corrcoef(est, true)[0, 1] > 0.9 and abs(m.gam - 0.25) < 0.1
    r = m.predict(["T0", "T1"], ["T2", "T3"]); assert np.allclose(r["P"].sum(1), 1) and (r["P"] > 0).all()

def test_market_helpers():
    p = implied(np.array([2.0]), np.array([3.5]), np.array([4.0])); assert np.isclose(p.sum(), 1)
    P = np.array([[.5, .3, .2]] * 50); odds = np.array([[1.8, 3.0, 4.0]] * 50)   # p*odds<1 everywhere -> no bets
    assert kelly_backtest(P, odds, np.zeros(50, int))["bets"] == 0
    rng = np.random.default_rng(0); P = np.tile([.5, .3, .2], (4000, 1)); y = rng.choice(3, 4000, p=[.5, .3, .2])
    r = kelly_backtest(P, np.tile([2.3, 3.6, 5.5], (4000, 1)), y)               # true edge exists in the fixture
    assert r["bets"] > 0 and r["final_bankroll"] > 1

def test_conformal_q_finite_sample_rule():
    r = np.arange(1, 10)                                    # n=9, level .8 -> k=ceil(10*.8)=8 -> 8th smallest |r|
    assert conformal_q(r, .8) == 8 and conformal_q(-r, .8) == 8
    assert conformal_q(r, .99) == 9                          # k > n falls back to the maximum

def test_compare_to_market_on_synthetic_odds():
    rng = np.random.default_rng(3); n = 600; P = rng.dirichlet([5, 3, 4], n); y = np.array([rng.choice(3, p=p) for p in P])
    d = pd.date_range("2023-01-01", periods=n); pred = pd.DataFrame({"Date": d, "HomeTeam": "A", "AwayTeam": [f"T{i}" for i in range(n)], "y": y})
    for c, k in zip("HDA", range(3)): pred[f"p_elo_logit_{c}"] = P[:, k]
    odds = pred[["Date", "HomeTeam", "AwayTeam"]].copy()
    for c, k in zip("HDA", range(3)): odds[f"B365{c}"] = 1 / (P[:, k] * 1.05)       # market that knows the truth, 5% margin
    r = compare_to_market(pred, odds, models=("elo_logit",), n_boot=200)
    assert r["n_matches"] == n and abs(r["elo_logit"]["minus_market"]) < 1e-9       # identical probabilities -> identical RPS
    import pytest
    with pytest.raises(ValueError): compare_to_market(pred, odds.iloc[:100], models=("elo_logit",))
