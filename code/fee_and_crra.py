"""Solvers for the fee problem and for constant relative risk aversion."""
import numpy as np
from scipy.optimize import brentq, minimize
from model import disc, seg_value


# ------------------------------------------------------------------ B
def xs(p, L, W0, W1, z):
    er, eg = np.exp(p.r * L), np.exp(p.g * L)
    return p.rho * (W0 * er + z * (er - 1) / p.r - W1) / (er - eg)


def Jfee(p, m, t1, t2, Z, f):
    if not (0 < t1 < t2 < p.T):
        return -np.inf
    a1 = xs(p, t1, 0.0, m, Z)
    a2 = xs(p, t2 - t1, m, m, Z - f)
    a3 = xs(p, p.T - t2, m, 0.0, Z)
    if min(a1, a2, a3) <= 0:
        return -np.inf
    return (seg_value(p, 0, t1, a1) + seg_value(p, t1, t2 - t1, a2)
            + seg_value(p, t2, p.T - t2, a3) + p.theta * disc(p, t1, t2))


def V0z(p, Z):
    return seg_value(p, 0, p.T, xs(p, p.T, 0, 0, Z))


def pursue_fee(p, m, Z, f, start):
    best = None
    ts = np.linspace(0.5, p.T - 0.05, 90)
    grid = [(Jfee(p, m, a, b, Z, f), a, b) for i, a in enumerate(ts) for b in ts[i + 1:]]
    top = max(grid)
    for st in (start, (top[1], top[2]), (start[0] - 4, start[1])):
        res = minimize(lambda u: -Jfee(p, m, u[0], u[1], Z, f)
                       if np.isfinite(Jfee(p, m, u[0], u[1], Z, f)) else 1e12,
                       np.array(st), method="Nelder-Mead",
                       options=dict(xatol=1e-11, fatol=1e-14, maxiter=5000, maxfev=5000))
        if best is None or res.fun < best.fun:
            best = res
    return -best.fun, best.x


# ------------------------------------------------------------------ C
def crra_J(p, sig, m, t1, t2):
    if not (0 < t1 < t2 <= p.T + 1e-12):
        return -np.inf
    k = p.g / sig
    def seg(t0, L, W0, W1):
        if L <= 1e-12:
            return 0.0
        n = p.r - k
        annu = L if abs(n) < 1e-12 else -np.expm1(-n * L) / n
        res = W0 + (-np.expm1(-p.r * L)) / p.r - W1 * np.exp(-p.r * L)
        if res <= 0:
            return -np.inf
        x0 = res / annu
        e = k * (1 - sig) - p.rho
        I = L if abs(e) < 1e-12 else np.expm1(e * L) / e
        return np.exp(-p.rho * t0) * x0 ** (1 - sig) / (1 - sig) * I
    if p.T - t2 <= 1e-9:
        v = seg(0, t1, 0, m) + seg(t1, p.T - t1, m, m)
        t2 = p.T
    else:
        v = seg(0, t1, 0, m) + seg(t1, t2 - t1, m, m) + seg(t2, p.T - t2, m, 0)
    return v + p.theta * disc(p, t1, t2)


def crra_pursue(p, sig, m, n=240):
    tm = np.log1p(p.r * m) / p.r
    t = np.linspace(tm * 1.0001, p.T, n)
    cands = []
    for i, a in enumerate(t[:-1]):
        for b in t[i + 1:]:
            v = crra_J(p, sig, m, a, b)
            if np.isfinite(v):
                cands.append((v, a, b))
    cands.sort(reverse=True)
    best = None
    for v, a, b in cands[:5]:
        corner = b >= p.T - 1e-9
        if corner:
            res = minimize(lambda u: -np.nan_to_num(crra_J(p, sig, m, u[0], p.T), neginf=-1e18),
                           [a], method="Nelder-Mead",
                           options=dict(xatol=1e-12, fatol=1e-16, maxiter=3000))
            r = (-res.fun, res.x[0], p.T)
        else:
            res = minimize(lambda u: -np.nan_to_num(crra_J(p, sig, m, u[0], u[1]), neginf=-1e18),
                           [a, b], method="Nelder-Mead",
                           options=dict(xatol=1e-12, fatol=1e-16, maxiter=6000))
            r = (-res.fun, res.x[0], res.x[1])
        if best is None or r[0] > best[0]:
            best = r
    n_ = p.r - p.g / sig
    x0 = (-np.expm1(-p.r * p.T)) / p.r / (-np.expm1(-n_ * p.T) / n_)
    e = p.g / sig * (1 - sig) - p.rho
    v0 = x0 ** (1 - sig) / (1 - sig) * np.expm1(e * p.T) / e
    return best, v0
