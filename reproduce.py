"""Reproduces the numbers in the tables of the paper and the main figures quoted in the text.

Usage:  python reproduce.py            (tables 1 to 3 and the numbers of Sections 4, 6 and 7)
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
from fee_and_crra import pursue_fee, V0z                       # noqa: E402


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


def fee(eta, q, rule, theta=2.0):
    base = P(theta=theta)
    m = critical(P(theta=eta), n=200)
    s = pursue(P(theta=eta), m)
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


def script(name, *calls):
    """runs functions of one of the library scripts and prints their output"""
    mod = __import__(name)
    for c in calls:
        getattr(mod, c)()


if __name__ == "__main__":
    if sys.argv[1:] == ["figures"]:
        os.chdir(os.path.join(HERE, "code"))
        import runpy
        runpy.run_path("figures.py", run_name="__main__")
    else:
        table_theta()
        table_fee()
        print("Table 3, the switch for risk aversion 10 (Section 4), two incomes (Section 6)")
        script("careers_two_incomes", "part_a", "part_b", "part_c")
        print("Abundant status and the cohort denominator (Section 6 and supplement)")
        script("abundant_status", "part_a", "part_b")
