"""Table 3 (risky careers), the switch between exit patterns at risk aversion 10,
and the economy with two incomes."""
import numpy as np
from scipy.optimize import brentq, minimize
from model import P, pursue, critical
from fee_and_crra import crra_pursue, crra_J, pursue_fee, V0z
from careers_draws import branch

p = P()
mh = critical(p)
s0 = pursue(p, mh)


# ---------------------------------------------------------------- A
def part_a():
    at, D = branch(p.r, p.rho, p.T, p.theta)
    s_hat = brentq(lambda s: at(s)[2], 0.2 * p.T, 0.6 * p.T, xtol=1e-13)

    def mism(s):
        _, y, v, phi, lam = at(s)
        return (phi - lam * y) - (D * np.log(D / lam) - D)

    s_H = brentq(mism, s_hat + 1e-9, 0.9 * p.T, xtol=1e-13)
    _, y_H, _, _, lam = at(s_H)
    y_L, y_hat = D / lam, at(s_hat)[1]
    tau_hat, tau_H = s_hat / p.T, s_H / p.T
    q_bar = tau_H * (y_hat - y_L) / (y_H - y_L)
    print(f"A) tau_hat={tau_hat:.6f} tau_H={tau_H:.6f} q_bar={q_bar:.6f} "
          f"y_L/y_hat={y_L / y_hat:.6f} y_H/y_hat={y_H / y_hat:.6f} "
          f"limit M^c/M*={y_hat / y_L:.6f}")
    for q in (0.01, 0.05, 0.10, 0.20, 0.30, 0.35):
        ys = y_L + q / tau_H * (y_H - y_L)
        k = ys / y_L
        gain = np.expm1(k - 1 - np.log(k))
        print(f"  q={q:.2f}: winners={q / tau_H:.4f} M^c/M*={y_hat / ys:.4f} "
              f"gain={100 * gain:.4f}%")


# ---------------------------------------------------------------- B
def part_b():
    ps = P(r=0.059842, rho=0.018968, T=18.777, theta=0.079708)
    sig = 10.0

    def interior_minus_corner(m):
        def best(corner):
            if corner:
                f = lambda u: -crra_J(ps, sig, m, u[0], ps.T)
                r = minimize(f, [5.9], method="Nelder-Mead",
                             options=dict(xatol=1e-12, fatol=1e-17, maxiter=4000))
                return -r.fun, r.x[0], ps.T
            f = lambda u: -crra_J(ps, sig, m, u[0], u[1]) if u[1] < ps.T - 1e-6 else 1e30
            r = minimize(f, [5.8, 18.3], method="Nelder-Mead",
                         options=dict(xatol=1e-12, fatol=1e-17, maxiter=8000, maxfev=8000))
            return -r.fun, r.x[0], r.x[1]
        a, b = best(False), best(True)
        return a[0] - b[0], (a[2] - a[1]) / ps.T, (b[2] - b[1]) / ps.T

    m_sw = brentq(lambda m: interior_minus_corner(m)[0], 0.561, 0.569, xtol=1e-10)
    _, tau_i, tau_c = interior_minus_corner(m_sw)
    print(f"B) switch at M={m_sw:.6f}: tau interior={tau_i:.5f} tau until the end={tau_c:.5f}")
    q = 0.675

    def tau(m):
        (v, a, b), _ = crra_pursue(ps, sig, m)
        return (b - a) / ps.T

    m1 = brentq(lambda m: tau(m) - q, 0.52, 0.56, xtol=1e-7)
    m3 = brentq(lambda m: tau(m) - q, 0.575, 0.60, xtol=1e-7)
    print(f"  q={q}: lines M={m1:.5f}, {m_sw:.5f} (mixture {(q - tau_i) / (tau_c - tau_i):.3f} "
          f"until the end), {m3:.5f}")


# ---------------------------------------------------------------- C
def line_two_types(f, mass_hi, z, q):
    """two types (incomes 1 and z), date balance; returns M and the marginal type"""
    Z = 1 + q * f

    def share(M, inc, mass):
        """mass above the line of a type with income inc"""
        zz = 1.0 if inc == 1.0 else inc
        m, fz = M / zz, f / zz
        Zz = 1 + q * f / zz
        V, (a, b) = pursue_fee(p, m, Zz, fz, (s0["t1"], s0["t2"]))
        return V - V0z(p, Zz), mass * (b - a) / p.T

    def excess(M):
        tot = 0.0
        for inc, mass in ((1.0, 1 - mass_hi), (z, mass_hi)):
            g, sh = share(M, inc, mass)
            tot += sh if g > 0 else 0.0
        return tot - q

    # line at which each type is indifferent
    out = {}
    for name, inc, mass in (("low", 1.0, 1 - mass_hi), ("high", z, mass_hi)):
        lo, hi = 0.5 * mh * inc, 1.2 * mh * inc
        Mi = brentq(lambda M: share(M, inc, mass)[0], lo, hi, xtol=1e-10)
        other = (z, mass_hi) if inc == 1.0 else (1.0, 1 - mass_hi)
        go, sho = share(Mi, *other)
        base = sho if go > 0 else 0.0
        own = share(Mi, inc, mass)[1]
        frac = (q - base) / own
        if 0 <= frac <= 1:
            out = dict(M=Mi, marginal=name, fraction=frac)
    return out


def gain_two(f, mass_hi, z, q, M):
    res = {}
    for name, inc in (("low", 1.0), ("high", z)):
        m, fz, Zz = M / inc, f / inc, 1 + q * f / inc
        V, _ = pursue_fee(p, m, Zz, fz, (s0["t1"], s0["t2"]))
        base_m = None
        res[name] = (max(V, V0z(p, Zz)), m)
    return res


def part_c():
    q, z = 0.01, 10.0
    tau_hat = s0["tau"]
    for mass_hi, label in ((0.005, "few high incomes: low type marginal"),
                           (0.10, "many high incomes: high type marginal")):
        e0 = line_two_types(0.0, mass_hi, z, q)
        f = 0.05
        e1 = line_two_types(f, mass_hi, z, q)
        print(f"C) {label}: M0={e0.get('M'):.3f} marginal={e0.get('marginal')} "
              f"fraction={e0.get('fraction'):.3f}; with f={f}: M={e1.get('M'):.3f}", flush=True)
        g0, g1 = gain_two(0.0, mass_hi, z, q, e0["M"]), gain_two(f, mass_hi, z, q, e1["M"])
        for k, inc in (("low", 1.0), ("high", z)):
            V0 = max(g0[k][0], V0z(p, 1.0))
            print(f"     type {k}: change in utility per unit of fee = "
                  f"{(g1[k][0] - V0) / f:+.4f}")
    # between the two regimes the line is set by the intensive margin of a type that
    # pursues strictly; the kink is at the mass at which that type becomes indifferent
    knife = q / tau_hat
    print(f"  critical mass of the high type q/tau_hat={knife:.5f}")
    for mass_hi in (knife * 0.9, knife * 0.999, knife * 1.001, knife * 1.1):
        M0 = line_general(0.0, mass_hi, z, q)
        ds = [(line_general(e, mass_hi, z, q) - M0) / e for e in (0.02, 0.01)]
        print(f"  mass={mass_hi:.5f}: M0={M0:.3f} dM/df (steps 0.02 and 0.01)="
              f"{ds[0]:+.4f} {ds[1]:+.4f}", flush=True)


def line_general(f, mass_hi, z, q):
    """equilibrium line by bisection on aggregate demand (allows a jump)"""
    def demand(M):
        tot = 0.0
        for inc, mass in ((1.0, 1 - mass_hi), (z, mass_hi)):
            m, fz = M / inc, f / inc
            Zz = 1 + q * f / inc
            V, (a, b) = pursue_fee(p, m, Zz, fz, (s0["t1"], s0["t2"]))
            if V > V0z(p, Zz):
                tot += mass * (b - a) / p.T
        return tot

    lo, hi = 0.6 * mh, 1.1 * mh * z
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if demand(mid) > q else (lo, mid)
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    import sys
    for part in (sys.argv[1:] or "abcde"):
        for ch in part:
            globals()["part_" + ch]()
