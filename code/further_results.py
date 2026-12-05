"""Numbers quoted after the propositions of the paper:
 A) critical share as the taste varies, and its maximum;
 B) a + b > T and kappa < 1 in random economies and on the plain path;
 C) fees under cohort balance;
 D) derivative of the line with two incomes;
 E) risky careers near tau_H: elasticity and bound;
 F) turning points of income in the last appendix."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from model import P, plain, critical, pursue, wealth
from fee_parametrization import fee_param
from careers_draws import branch


def part_a():
    for th in (0.001, 0.01, 0.1, 2.0, 10.0):
        p = P(theta=th)
        m = critical(p, n=200)
        print(f"A) theta={th}: m_hat={m:.3f} tau_hat={pursue(p, m)['tau']:.4f}", flush=True)

    def neg(lt):
        p = P(theta=np.exp(lt))
        return -pursue(p, critical(p, n=160))["tau"]

    res = minimize_scalar(neg, bounds=(np.log(0.2), np.log(1.5)), method="bounded", options=dict(xatol=1e-4))
    print(f"   maximum of tau_hat={-res.fun:.4f} at theta={np.exp(res.x):.3f}", flush=True)


def part_b():
    rng = np.random.default_rng(18)
    worst_ab, worst_k, n = np.inf, -np.inf, 0
    while n < 30:
        rr = rng.uniform(0.01, 0.1)
        rh = rr * rng.uniform(0.1, 0.95)
        TT, th = rng.uniform(20, 70), rng.uniform(0.1, 4)
        p = P(r=rr, rho=rh, T=TT, theta=th)
        m = critical(p, n=140)
        s = pursue(p, m * rng.uniform(0.6, 1.0))
        if s is None or s["t2"] >= TT - 1e-6:
            continue
        pv = lambda u, v: (np.exp(-rr * u) - np.exp(-rr * v)) / rr
        k = pv(s["t1"], s["t2"]) / (s["tau"] * pv(0, TT))
        worst_ab = min(worst_ab, (s["t1"] + s["t2"]) / TT)
        worst_k = max(worst_k, k)
        n += 1
    print(f"B) 30 draws: smallest (a+b)/T={worst_ab:.4f}; largest kappa={worst_k:.4f}", flush=True)
    p = P()
    pl = plain(p)
    tt = np.linspace(0, p.T, 200001)
    W = wealth(p, 0, pl["x0"], tt)
    for q in (0.02, 0.3, 0.7, 0.98):
        m = np.quantile(W, 1 - q)
        idx = np.where(W >= m)[0]
        print(f"   plain path q={q}: (a+b)/T={(tt[idx[0]] + tt[idx[-1]]) / p.T:.4f}")


def part_c():
    q = 0.01
    for eta in (1e-3, 0.05, 0.2, 0.39, 0.5, 0.68, 0.8, 1.2):
        e = fee_param(eta, q, rule="cohort")
        print(f"C) cohort eta={eta}: f={e['f']:.5f}", flush=True)
    res = minimize_scalar(lambda u: -fee_param(u, q, rule="cohort")["f"], bounds=(0.4, 1.1), method="bounded",
                          options=dict(xatol=1e-4))
    print(f"   largest fee under cohort balance: f={-res.fun:.4f} at eta={res.x:.3f} (f(0)=1.03222)")


def part_d():
    q, z, mass = 0.01, 10.0, 0.02
    p = P()
    mh = critical(p, n=160)
    mq = brentq(lambda m: mass * pursue(p, m)["tau"] - q, 0.2 * mh, 0.9999 * mh)
    h = 1e-4 * mq
    dm = (pursue(p, mq + h)["tau"] - pursue(p, mq - h)["tau"]) / (2 * h)
    dt = (pursue(P(theta=2 + 1e-4), mq)["tau"] - pursue(P(theta=2 - 1e-4), mq)["tau"]) / 2e-4
    Mp = (q * mq * dm + dt / (1 + p.r * mq)) / dm
    print(f"D) high mass {mass}: m={mq:.4f}; M' from the formula={Mp:.4f} (finite difference: -2.3148)")


def part_e():
    for th in (2.0, 0.1):
        p = P(theta=th)
        at, D = branch(p.r, p.rho, p.T, th)
        s_hat = brentq(lambda s: at(s)[2], 0.05 * p.T, 0.95 * p.T, xtol=1e-13)

        def mism(s):
            _, y, v, phi, lam = at(s)
            yL = D / lam
            return (phi - lam * y) - (D * np.log(yL) - D)

        grid = np.linspace(s_hat + 1e-9, 0.97 * p.T, 200)
        vals = [mism(s) for s in grid]
        i = next(i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0)
        sH = brentq(mism, grid[i], grid[i + 1], xtol=1e-13)
        y = at(sH)[1]
        h = 1e-4
        y1, y2 = at(sH - h)[1], at(sH + h)[1]
        dty = (2 * h / p.T) / (y2 - y1)
        mH = 1 / y
        eps = dty / mH ** 2 * mH / (sH / p.T)
        v1, v2 = at(sH - h)[2], at(sH + h)[2]
        PH = -(v2 - v1) / (1 / y2 - 1 / y1)
        print(f"E) theta={th}: tau_H={sH / p.T:.4f} elasticity={eps:.4f} bound={1 + D / (mH * PH):.4f}", flush=True)


def part_f():
    t = np.linspace(0, 1, 200001)
    W = 0.02 * np.sin(2 * np.pi * t) ** 2
    z = np.exp(t) + np.gradient(W, t) - 2 * W
    s = np.sign(np.diff(z))
    turns = t[1:-1][np.diff(s) != 0]
    print(f"F) income of the last appendix: turning points at t={np.round(turns, 3)}; starts "
          f"{'rising' if s[0] > 0 else 'falling'}, ends {'rising' if s[-1] > 0 else 'falling'}")


if __name__ == "__main__":
    # inadmissible trial windows in the search for the critical line divide by zero harmlessly
    np.seterr(divide="ignore", invalid="ignore")
    for f in (part_f, part_d, part_e, part_c, part_b, part_a):
        f()
