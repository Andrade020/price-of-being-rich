"""Continuation values at an imposed new line and fee (part_a, supplement S.4), global
search over pairs of dates in the example with risk aversion 10 (part_b) and a check
of the bound in the proof of Theorem 4(a) (part_c)."""
import numpy as np
from scipy.optimize import minimize
from model import P, plain, critical, pursue, disc, seg_value, wealth
from fee_and_crra import xs
from sigma_draws import E


def part_a():
    p = P()
    mh = critical(p, n=200)
    s0 = pursue(p, mh)
    q, f = 0.01, 0.691445
    Z = 1 + q * f
    m_new = 0.924999 * mh
    t1o, t2o = s0["t1"], s0["t2"]
    a1, a2, a3 = s0["x"]
    pl = plain(p)

    def old(age, pursuer):
        if not pursuer:
            return (wealth(p, 0, pl["x0"], age),
                    seg_value(p, age, p.T - age, pl["x0"] * np.exp(p.g * age)))
        V, W = 0.0, None
        for a, b, W0, x0 in ((0.0, t1o, 0.0, a1), (t1o, t2o, mh, a2), (t2o, p.T, mh, a3)):
            if b <= age:
                continue
            s = max(a, age)
            V += seg_value(p, s, b - s, x0 * np.exp(p.g * (s - a)))
            if W is None:
                W = wealth(p, W0, x0, s - a)
        V += p.theta * disc(p, max(t1o, age), t2o) if t2o > age else 0.0
        return W, V

    def new(age, W):
        L = p.T - age
        best = -np.inf
        if W < m_new:
            x = xs(p, L, W, 0.0, Z)
            if x > 0:
                u = np.linspace(0, L, 4000)
                R = np.exp(p.r * u)
                k = p.g
                path = R * W + Z * (R - 1) / p.r - x * (R - np.exp(k * u)) / (p.r - k)
                if path.max() < m_new:
                    best = seg_value(p, age, L, x)

        def val(b):
            b1, b2 = b
            if not (age + 1e-6 < b1 < b2 < p.T):
                return 1e12
            y = (xs(p, b1 - age, W, m_new, Z), xs(p, b2 - b1, m_new, m_new, Z - f),
                 xs(p, p.T - b2, m_new, 0.0, Z))
            if min(y) <= 0:
                return 1e12
            return -(p.theta * disc(p, b1, b2) + seg_value(p, age, b1 - age, y[0])
                     + seg_value(p, b1, b2 - b1, y[1]) + seg_value(p, b2, p.T - b2, y[2]))

        def val_in(b):
            b2 = b[0]
            if not (age < b2 < p.T):
                return 1e12
            y = (xs(p, b2 - age, W, m_new, Z - f), xs(p, p.T - b2, m_new, 0.0, Z))
            if min(y) <= 0:
                return 1e12
            return -(p.theta * disc(p, age, b2) + seg_value(p, age, b2 - age, y[0])
                     + seg_value(p, b2, p.T - b2, y[1]))

        if W >= m_new:
            for st in np.linspace(age + 0.05, p.T - 0.05, 9):
                r = minimize(val_in, [st], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=3000))
                best = max(best, -r.fun)
        else:
            for lo in (age + 0.3, 0.5 * (age + p.T), max(age + 0.5, t1o - 2)):
                for hi in (p.T - 0.5, t2o):
                    if lo < hi:
                        r = minimize(val, (lo, hi), method="Nelder-Mead",
                                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=5000, maxfev=5000))
                        best = max(best, -r.fun)
        return best

    print(f"A) f={f}, new line {m_new:.4f}, original entry {t1o:.2f}")
    for age in (5.0, 20.0, 30.0, 39.0, 45.0, 55.0, 59.0):
        row = []
        for pursuer in (False, True):
            W, V = old(age, pursuer)
            row.append(100 * np.expm1((new(age, W) - V) / disc(p, age, p.T)))
        print(f"   age {age:4.0f}: non-pursuer {row[0]:+.3f}% | pursuer {row[1]:+.3f}%", flush=True)


def part_b():
    e = E(0.059842, 0.018968, 18.777, 0.079708, 10.0)
    for M in (0.535599, 0.565019, 0.593541):
        vb, a, b = e.best(M)
        tmin = np.log1p(e.r * M) / e.r
        t = np.linspace(tmin * 1.00001, e.T, 6001)
        best_in, best_end, arg = -np.inf, -np.inf, None
        for i0 in range(0, len(t) - 1, 200):
            A, B = np.meshgrid(t[i0:i0 + 200], t, indexing="ij")
            v = e.J(M, A, B)
            v = np.where(np.isfinite(v), v, -np.inf)
            vi, ve = v[:, :-1], v[:, -1]
            if vi.max() > best_in:
                i, j = np.unravel_index(np.argmax(vi), vi.shape)
                best_in, arg = vi.max(), (A[i, j], B[i, j])
            best_end = max(best_end, ve.max())
        print(f"B) M={M}: solver={vb:.9f}; 6001x6001 grid: interior={best_in:.9f} at "
              f"({arg[0]:.3f},{arg[1]:.3f}) until T={best_end:.9f}; plain={float(e.v0):.6f}; "
              f"grid above the solver by {max(best_in, best_end) - vb:.1e}", flush=True)


def part_c():
    rng = np.random.default_rng(11)
    worst = -np.inf
    for _ in range(25):
        r, rho = 0.08, 0.02
        T, th = rng.uniform(30, 70), rng.uniform(0.5, 6)
        eta = rng.uniform(0.05, th * 0.98)
        p = P(r=r, rho=rho, T=T, theta=eta)
        m = critical(p, n=140)
        s = pursue(p, m)
        q = 0.9 * s["tau"]
        pv = lambda u, v: (np.exp(-r * u) - np.exp(-r * v)) / r
        kap = pv(s["t1"], s["t2"]) / (s["tau"] * pv(0, T))
        lhs = q * kap * (1 + r * m) * (1 - np.exp(eta - th))
        bound = -np.expm1(-r * (s["t2"] - s["t1"])) / -np.expm1(-r * T)
        worst = max(worst, lhs - bound)
        assert lhs < 1
    print(f"C) 25 draws: largest (q*kappa*chi - bound) = {worst:.3e} (should be negative)")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
