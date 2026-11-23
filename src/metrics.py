import numpy as np
def onehot(y, k=3): o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1; return o
def rps_each(P, y):
    cp, cy = np.cumsum(P, 1)[:, :-1], np.cumsum(onehot(y), 1)[:, :-1]
    return ((cp - cy) ** 2).sum(1) / (P.shape[1] - 1)
def rps(P, y): return float(rps_each(P, y).mean())
def logloss_each(P, y): return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
def logloss(P, y): return float(logloss_each(P, y).mean())
def brier(P, y): return float(((P - onehot(y)) ** 2).sum(1).mean())
def acc(P, y): return float((P.argmax(1) == y).mean())
def ece(P, y, bins=10):
    """Classwise expected calibration error (equal-frequency bins), averaged over classes."""
    Y, tot = onehot(y), 0.0
    for k in range(P.shape[1]):
        o = np.argsort(P[:, k]); chunks = np.array_split(o, bins)
        tot += sum(len(c) / len(y) * abs(P[c, k].mean() - Y[c, k].mean()) for c in chunks if len(c))
    return float(tot / P.shape[1])
def paired_boot(a, b, n=2000, seed=0):
    """95% CI of mean(a-b) over matches (a,b: per-match losses)."""
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
