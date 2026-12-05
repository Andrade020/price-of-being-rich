"""Exact solver of the life-cycle problem with a wealth line (logarithmic utility)."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, brentq


@dataclass(frozen=True)
class P:
    r: float = np.log(1.04)
    rho: float = np.log(1.03)
    T: float = 62.0
    theta: float = 2.0

    @property
    def g(self):
        return self.r - self.rho


def disc(p, a, b):
    """int_a^b e^{-rho t} dt"""
    return (np.exp(-p.rho * a) - np.exp(-p.rho * b)) / p.rho


def seg_value(p, t0, L, x0):
    """int_{t0}^{t0+L} e^{-rho t} log x(t) dt with x(t) = x0 e^{g (t - t0)}"""
    e = np.exp(-p.rho * L)
    I0 = (1 - e) / p.rho                      # int_0^L e^{-rho s} ds
    I1 = (1 - e * (1 + p.rho * L)) / p.rho ** 2   # int_0^L s e^{-rho s} ds
    return np.exp(-p.rho * t0) * (np.log(x0) * I0 + p.g * I1)


def x_start(p, L, W0, W1):
    """initial consumption that takes wealth from W0 to W1 in L years (z = 1)"""
    er, eg = np.exp(p.r * L), np.exp(p.g * L)
    return p.rho * (W0 * er + (er - 1) / p.r - W1) / (er - eg)


def wealth(p, W0, x0, s):
    er, eg = np.exp(p.r * s), np.exp(p.g * s)
    return W0 * er + (er - 1) / p.r - x0 * (er - eg) / p.rho


def plain(p):
    """no status: value, initial consumption, peak wealth, age at the peak"""
    x0 = x_start(p, p.T, 0.0, 0.0)
    s = np.linspace(0, p.T, 20001)
    W = wealth(p, 0.0, x0, s)
    i = int(np.argmax(W))
    f = lambda u: p.r * wealth(p, 0.0, x0, u) + 1 - x0 * np.exp(p.g * u)
    tpk = brentq(f, s[max(i - 2, 0)], s[min(i + 2, len(s) - 1)])
    return dict(V=seg_value(p, 0.0, p.T, x0), x0=x0, Wmax=wealth(p, 0.0, x0, tpk), tpk=tpk)


def pieces(p, m, t1, t2):
    """initial consumption on the three pieces, or None if the window is not admissible"""
    if not (0 < t1 < t2 < p.T):
        return None
    K = p.r * m + 1.0                      # total income at the line
    a1 = x_start(p, t1, 0.0, m)
    a2 = x_start(p, t2 - t1, m, m)
    a3 = x_start(p, p.T - t2, m, 0.0)
    if a1 <= 0:
        return None
    # reaches the line from below, leaves it downwards
    if a1 * np.exp(p.g * t1) > K * (1 + 1e-9) or a3 < K * (1 - 1e-9):
        return None
    return a1, a2, a3


def J(p, m, t1, t2):
    a = pieces(p, m, t1, t2)
    if a is None:
        return -np.inf
    v = (seg_value(p, 0.0, t1, a[0]) + seg_value(p, t1, t2 - t1, a[1])
         + seg_value(p, t2, p.T - t2, a[2]))
    return v + p.theta * disc(p, t1, t2)


def _grid_start(p, m, n):
    t = np.linspace(0, p.T, n + 2)[1:-1]
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    K = p.r * m + 1.0
    with np.errstate(all="ignore"):
        a1 = x_start(p, t1, 0.0, m)
        a2 = x_start(p, np.maximum(t2 - t1, 1e-9), m, m)
        a3 = x_start(p, p.T - t2, m, 0.0)
        ok = (t2 > t1) & (a1 > 0) & (a1 * np.exp(p.g * t1) <= K) & (a3 >= K)
        v = (seg_value(p, 0.0, t1, np.where(ok, a1, 1.0))
             + seg_value(p, t1, np.maximum(t2 - t1, 1e-9), a2)
             + seg_value(p, t2, p.T - t2, a3) + p.theta * disc(p, t1, t2))
    v = np.where(ok, v, -np.inf)
    return t, v


def pursue(p, m, n=200, starts=4):
    """best path that reaches the line. Returns None if none is admissible."""
    t, v = _grid_start(p, m, n)
    order = np.argsort(v, axis=None)[::-1]
    seeds = []
    # starting points near the earliest date at which the line can be reached (this matters
    # when m is small and entry falls before the first grid point)
    tmin = np.log1p(p.r * m) / p.r
    extra = []
    for a in (1.05, 1.5, 3.0):
        for b in (0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999):
            if np.isfinite(J(p, m, a * tmin, b * p.T)):
                extra.append((J(p, m, a * tmin, b * p.T), (a * tmin, b * p.T)))
    if extra:
        seeds.append(max(extra)[1])
    for k in order:
        i, j = np.unravel_index(k, v.shape)
        if not np.isfinite(v[i, j]):
            break
        if all(abs(t[i] - a) + abs(t[j] - b) > 4 for a, b in seeds):
            seeds.append((t[i], t[j]))
        if len(seeds) >= starts:
            break
    if not seeds:
        return None
    best = None
    for s in seeds:
        res = minimize(lambda u: -J(p, m, u[0], u[1]) if np.isfinite(J(p, m, u[0], u[1])) else 1e12,
                       np.array(s), method="Nelder-Mead",
                       options=dict(xatol=1e-11, fatol=1e-14, maxiter=4000, maxfev=4000))
        if best is None or res.fun < best.fun:
            best = res
    t1, t2 = best.x
    return dict(V=-best.fun, t1=t1, t2=t2, tau=(t2 - t1) / p.T, x=pieces(p, m, t1, t2))


def gain(p, m, n=200):
    """v(m) = value of pursuing minus value without status"""
    s = pursue(p, m, n=n)
    return -np.inf if s is None else s["V"] - plain(p)["V"]


def critical(p, hi=None, n=200):
    """m_hat: largest ratio of line to income at which pursuing is worthwhile"""
    lo = plain(p)["Wmax"]
    assert gain(p, lo, n) > 0
    hi = lo * 2 if hi is None else hi
    while gain(p, hi, n) > 0:
        lo, hi = hi, hi * 1.6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gain(p, mid, n) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9 * hi:
            break
    return 0.5 * (lo + hi)
