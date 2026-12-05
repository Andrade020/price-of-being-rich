"""Fee with abundant status (part_a) and the denominator under cohort balance (part_b)."""
import numpy as np
from scipy.optimize import brentq
from model import P, critical, pursue, disc


def line_all(p, q):
    """line when everyone pursues: the interval has length qT"""
    mh = critical(p, n=160)
    sh = pursue(p, mh)
    assert q > sh["tau"]
    lo, hi = 0.02, mh
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = pursue(p, mid)
        lo, hi = (mid, hi) if s["tau"] > q else (lo, mid)
    m = 0.5 * (lo + hi)
    return m, pursue(p, m), sh["tau"]


def part_a():
    q, eta = 0.9, 0.1
    for theta, rule in ((2.0, "cohort"), (5.0, "date")):
        base = P(theta=theta)
        m0, s0, th0 = line_all(base, q)
        pe = P(theta=eta)
        m1, s1, th1 = line_all(pe, q)
        pv = lambda a, b: (np.exp(-base.r * a) - np.exp(-base.r * b)) / base.r
        kap = 1.0 if rule == "date" else pv(s1["t1"], s1["t2"]) / (s1["tau"] * pv(0, base.T))
        chi = (1 + base.r * m1) * (1 - np.exp(eta - theta))
        f = chi / (1 - q * kap * chi)
        Z = 1 + q * kap * f
        D = disc(base, 0, base.T)
        V_no = s0["V"]
        V_fee = s1["V"] + D * np.log(Z)
        print(f"A) q={q} theta={theta} {rule}: tau_hat={th0:.4f}; no fee M={m0:.4f} V={V_no:.4f}; "
              f"with fee f={f:.4f} R={Z - 1:.4f} M={Z * m1:.4f} V={V_fee:.4f}; "
              f"consumption-equivalent change={100 * np.expm1((V_fee - V_no) / D):.2f}%", flush=True)


def part_b():
    r, rho, T, th, q = 0.08, 0.02, 60.0, 5.0, 0.1
    worst = 0.0
    for eta in (4.999, 4.55, 4.0, 3.0, 2.0, 1.0, 0.5):
        p = P(r=r, rho=rho, T=T, theta=eta)
        mh = critical(p, n=200)
        s = pursue(p, mh)
        pv = lambda a, b: (np.exp(-r * a) - np.exp(-r * b)) / r
        kap = pv(s["t1"], s["t2"]) / (s["tau"] * pv(0, T))
        chi = (1 + r * mh) * (1 - np.exp(eta - th))
        worst = max(worst, q * kap * chi)
        print(f"B) eta={eta}: kappa={kap:.4f} q*chi={q * chi:.4f} q*kappa*chi={q * kap * chi:.4f}", flush=True)
    print(f"B) largest q*kappa*chi on the grid: {worst:.4f}")


if __name__ == "__main__":
    part_a()
    part_b()
