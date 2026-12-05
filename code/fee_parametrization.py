"""Equilibria with a fee through the effective taste, for 0 < eta <= theta and q below
the critical share at eta."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from model import P, pursue, critical


# helper valid for 0 < eta <= theta and q below the critical share at eta
def fee_param(eta, q, rule="date", theta=2.0):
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
