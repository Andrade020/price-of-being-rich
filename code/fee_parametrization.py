"""Equilibria with a fee through the effective taste (Theorem 4 and supplement S.3).
Usage: python fee_parametrization.py"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from model import P, plain, pursue, critical, wealth
from fee_and_crra import pursue_fee, V0z


def fee_param(eta, q, rule="date", theta=2.0):
    """equilibrium with a fee at effective taste eta, for 0 < eta <= theta and q below the
    critical share at eta, so that the line is the critical line at eta"""
    base = P(theta=theta)
    pe = P(theta=eta)
    mh = critical(pe, n=160)
    s = pursue(pe, mh)
    pv = lambda a, b: (np.exp(-base.r * a) - np.exp(-base.r * b)) / base.r
    kap = 1.0 if rule == "date" else pv(s["t1"], s["t2"]) / (s["tau"] * pv(0, base.T))
    chi = (1 + base.r * mh) * (1 - np.exp(eta - theta))
    f = chi / (1 - q * kap * chi)
    Z = 1 + q * kap * f
    return dict(f=f, Z=Z, M=Z * mh, tau=s["tau"], t=(s["t1"], s["t2"]))


def eta_zero(q=0.01, theta=2.0):
    """fee at effective taste zero: everybody follows the plain path, and the line is the level
    that the plain path is at or above for a share q of life"""
    p = P(theta=theta)
    pl = plain(p)
    tt = np.linspace(0, p.T, 20001)
    W = wealth(p, 0, pl["x0"], tt)
    ip = int(np.argmax(W))
    pk = minimize_scalar(lambda u: -float(wealth(p, 0, pl["x0"], u)), bounds=(tt[ip] - 1, tt[ip] + 1),
                         method="bounded", options=dict(xatol=1e-12))
    tp = pk.x

    def dates(m):
        g = lambda u: float(wealth(p, 0, pl["x0"], u)) - m
        return brentq(g, 0, tp, xtol=1e-13), brentq(g, tp, p.T, xtol=1e-13)

    m0 = brentq(lambda m: (dates(m)[1] - dates(m)[0]) / p.T - q, 0.9 * -pk.fun, -pk.fun - 1e-9)
    a, b = dates(m0)
    r = p.r
    pv = lambda u, v: (np.exp(-r * u) - np.exp(-r * v)) / r
    chi = (1 + r * m0) * (1 - np.exp(-theta))
    for rule, kap in (("date", 1.0), ("cohort", pv(a, b) / (q * pv(0, p.T)))):
        f = chi / (1 - q * kap * chi)
        print(f"eta=0, {rule} balance: m0={m0:.6f} dates={a:.5f},{b:.5f} kappa={kap:.5f} f={f:.5f} "
              f"M={(1 + q * kap * f) * m0:.5f} R={q * kap * f:.6f}", flush=True)


def two_tastes(q=0.01, target=1.30):
    """date balance: the fee along the parametrization, and two effective tastes with the same fee"""
    print(f"f(eta), q={q}, theta=2, date balance")
    rows = []
    for eta in (0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.0, 1.1, 1.3, 1.5):
        e = fee_param(eta, q)
        rows.append((eta, e["f"]))
        print(f"   eta={eta:5.2f}: f={e['f']:.5f} M={e['M']:.4f} tau={e['tau']:.4f}", flush=True)
    g = lambda eta: fee_param(eta, q)["f"] - target
    roots = [brentq(g, rows[i][0], rows[i + 1][0], xtol=1e-9)
             for i in range(len(rows) - 1) if (rows[i][1] - target) * (rows[i + 1][1] - target) < 0]
    for eta in roots:
        e = fee_param(eta, q)
        p = P()
        V, _ = pursue_fee(p, e["M"], e["Z"], e["f"], e["t"])
        print(f"   f={target}: eta={eta:.5f} M={e['M']:.4f} tau={e['tau']:.4f} "
              f"indifference checked with the direct solver={V - V0z(p, e['Z']):.2e}", flush=True)


if __name__ == "__main__":
    eta_zero()
    two_tastes()
