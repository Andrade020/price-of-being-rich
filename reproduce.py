"""Reproduces the numbers in the tables of the paper and the main figures quoted in the text.

Usage:  python reproduce.py            (tables 1 to 3 and the numbers of Sections 4 to 8)
        python reproduce.py scope      (Corollary 3 and the cohort share of the gain only)
        python reproduce.py remark1    (the example with risk aversion 2 in Remark 1)
        python reproduce.py figures    (rebuilds the two figures; slower)
Requires Python 3 with numpy, scipy and matplotlib. Run from this folder.
"""
import contextlib
import io
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))
from model import P, critical, plain, pursue, disc, wealth  # noqa: E402
from fee_and_crra import pursue_fee, V0z, crra_pursue                       # noqa: E402


def table_theta():
    print("Table 1  theta, m_hat, tau_hat, entry, exit, jump at entry, cut in consumption (%)")
    for th in (0.1, 0.2, 0.5, 1.0, 2.0):
        p = P(theta=th)
        m = critical(p, n=200)
        s = pursue(p, m)
        a, b = s["t1"], s["t2"]
        x1, x2, _ = s["x"]
        jump = x2 / (x1 * np.exp((p.r - p.rho) * a))
        cut = 100 * (1 - np.exp(-th * disc(p, a, b) / disc(p, 0, p.T)))
        print(f"  {th:4.1f} {m:7.2f} {s['tau']:7.3f} {a:6.1f} {b:6.1f} {jump:6.2f} {cut:6.1f}")
    print(f"  peak wealth of the plain path: {plain(P())['Wmax']:.4f}")


def quantile_zero(q, p):
    """eta = 0: the line m_q(0) that the plain path is at or above for a share q of life,
    and the two crossing dates"""
    x0 = plain(p)["x0"]
    tp = brentq(lambda u: p.r * wealth(p, 0.0, x0, u) + 1 - x0 * np.exp(p.g * u), 1.0, p.T - 1.0)
    top = wealth(p, 0.0, x0, tp)

    def dates(m):
        g = lambda u: wealth(p, 0.0, x0, u) - m
        return brentq(g, 0.0, tp, xtol=1e-13), brentq(g, tp, p.T, xtol=1e-13)

    m = brentq(lambda m: (dates(m)[1] - dates(m)[0]) / p.T - q, 0.5 * top, top - 1e-12, xtol=1e-13)
    a, b = dates(m)
    return m, dict(t1=a, t2=b, tau=(b - a) / p.T)


def fee(eta, q, rule, theta=2.0):
    """equilibrium with a fee at effective taste eta (Theorem 4), for q below the critical
    share at eta; at eta = 0 the line is the quantile of the plain path"""
    base = P(theta=theta)
    if eta == 0:
        m, s = quantile_zero(q, base)
    else:
        m = critical(P(theta=eta), n=200)
        s = pursue(P(theta=eta), m)
        assert s["tau"] >= q, "q exceeds the critical share at this effective taste"
    assert abs(s["tau"] - q) < 1e-9 or eta > 0
    pv = lambda u, v: (np.exp(-base.r * u) - np.exp(-base.r * v)) / base.r
    kap = 1.0 if rule == "date" else pv(s["t1"], s["t2"]) / (s["tau"] * pv(0, base.T))
    chi = (1 + base.r * m) * (1 - np.exp(eta - theta))
    f = chi / (1 - q * kap * chi)
    R = q * kap * f
    return dict(f=f, R=R, M=(1 + R) * m, kap=kap)


def table_fee(q=0.01):
    print("Table 2  eta | date balance: f, M/M*, gain % | cohort balance: f, M/M*, gain %, kappa")
    m0 = critical(P(), n=200)
    for eta in (1.9, 1.7, 1.5, 1.3):
        d, c = fee(eta, q, "date"), fee(eta, q, "cohort")
        print(f"  {eta} | {d['f']:.3f} {d['M'] / m0:.3f} {100 * d['R']:.2f} | "
              f"{c['f']:.3f} {c['M'] / m0:.3f} {100 * c['R']:.2f} {c['kap']:.4f}")
    h = 1e-4
    for rule in ("date", "cohort"):
        a, b = fee(2.0 - h, q, rule), fee(2.0 - 2 * h, q, rule)
        slope = (4 * (a["M"] - m0) - (b["M"] - m0)) / (4 * a["f"] - b["f"])
        print(f"  slope dM/df at zero, {rule} balance: {slope:.3f}")
    for rule in ("date", "cohort"):
        res = minimize_scalar(lambda e: -fee(e, q, rule)["R"], bounds=(0.2, 1.4), method="bounded",
                              options=dict(xatol=1e-5))
        e = fee(res.x, q, rule)
        print(f"  largest transfer, {rule} balance: {100 * e['R']:.2f}% at eta={res.x:.3f}, f={e['f']:.3f}")


def scope(q=0.01):
    """Sections 5 and 8 (Corollary 3) and Section 6: peak wealth of the pursuer, density jump at the line,
    and the share of the date-balance gain kept under cohort balance at the same effective taste."""
    print("Section 8  theta, peak wealth of the pursuer / M, density just above / just below the line")
    for th in (0.1, 0.2, 0.5, 1.0, 2.0):
        p = P(theta=th)
        m = critical(p, n=200)
        s = pursue(p, m)
        a, b = s["t1"], s["t2"]
        x1, x2, x3 = s["x"]
        W = wealth(p, m, x2, np.linspace(0, b - a, 200001))
        K = 1 + p.r * m
        below = 1 / (K - x1 * np.exp(p.g * a)) + 1 / (x3 - K)
        above = 1 / (K - x2) + 1 / (x2 * np.exp(p.g * (b - a)) - K)
        print(f"  {th:4.1f} {W.max() / m:8.5f} {above / below:7.3f}")
    print("Section 6  eta, gain under date balance %, under cohort balance %, ratio, kappa")
    for eta in (1.9, 1.7, 1.5, 1.3, 1.0, 0.68, 0.3, 0.1, 0.0):
        d, c = fee(eta, q, "date"), fee(eta, q, "cohort")
        print(f"  {eta:4.2f} {100 * d['R']:7.3f} {100 * c['R']:7.3f} {c['R'] / d['R']:7.4f} {c['kap']:7.4f}")


def remark1():
    """Remark 1: with risk aversion 2 a higher line is left later (theta = 0.5)"""
    p = P(theta=0.5)
    print("Remark 1  sigma=2, theta=0.5: line, entry, exit, gain over the plain path")
    for m in (10.0, 14.0):
        (v, a, b), v0 = crra_pursue(p, 2.0, m)
        print(f"  {m:5.1f} {a:8.4f} {b:8.4f} {v - v0:9.5f}")


def script(name, *calls):
    """runs functions of one of the library scripts and prints their output"""
    mod = __import__(name)
    for c in calls:
        getattr(mod, c)()


if __name__ == "__main__":
    if sys.argv[1:] == ["scope"]:
        scope()
    elif sys.argv[1:] == ["remark1"]:
        remark1()
    elif sys.argv[1:] == ["figures"]:
        os.chdir(os.path.join(HERE, "code"))
        import runpy
        runpy.run_path("figures.py", run_name="__main__")
    else:
        table_theta()
        table_fee()
        scope()
        print("Table 3, the switch for risk aversion 10 (Supplement S.1), two incomes (Section 6)")
        script("careers_two_incomes", "part_a", "part_b", "part_c")
        print("Abundant status and the cohort denominator (Section 6 and supplement)")
        script("abundant_status", "part_a", "part_b")
