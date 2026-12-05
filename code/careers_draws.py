"""Random draws for the condition of Theorem 5(e).
Usage: python careers_draws.py 5000 20261205"""
import json, os, sys
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "logs", "careers_draws.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def branch(r, rho, T, th):
    """branch functions: s -> (a, y, v, phi, dphi)"""
    p = rho / r
    D = (-np.expm1(-rho * T)) / rho
    g = r - rho
    H = lambda w: np.log(w) + 1.0 / w
    c = lambda s: p * (-np.expm1(-r * s)) / (-np.expm1(-rho * s))

    def seg(t0, L, x0):
        e = np.exp(-rho * L)
        return np.exp(-rho * t0) * (np.log(x0) * (1 - e) / rho + g * (1 - e * (1 + rho * L)) / rho ** 2)

    def xa(L, W0, W1):
        er, eg = np.exp(r * L), np.exp(g * L)
        return rho * (W0 * er + (er - 1) / r - W1) / (er - eg)

    V0 = seg(0, T, xa(T, 0, 0))

    def at(s):
        cs = c(s)
        d = cs * np.exp(g * s)
        A = brentq(lambda w: H(w) - H(cs) - th, 1e-300, cs, xtol=1e-16, rtol=1e-15)
        hi = 2 * d
        while H(hi) < H(d) + th:
            hi *= 2
        B = brentq(lambda w: H(w) - H(d) - th, d, hi, xtol=1e-15, rtol=1e-15)
        L = T - s

        def gap(a):
            l = L - a
            return (np.exp(-r * a) * (1 + (A / p) * np.expm1(rho * a))
                    - np.exp(r * l) * (1 - (B / p) * (-np.expm1(-rho * l))))

        a = brentq(gap, 0.0, L, xtol=1e-14, rtol=1e-15)
        E = np.exp(-r * a) * (1 + (A / p) * np.expm1(rho * a))
        y = r * E / (1 - E)
        m = 1.0 / y
        a1, a2, a3 = xa(a, 0, m), xa(s, m, m), xa(T - a - s, m, 0)
        J = (seg(0, a, a1) + seg(a, s, a2) + seg(a + s, T - a - s, a3)
             + th * (np.exp(-rho * a) - np.exp(-rho * (a + s))) / rho)
        v = J - V0
        al, be = 1 / A - 1 / cs, 1 / d - 1 / B
        dphi = D / y + (np.exp(-rho * a) * al + np.exp(-rho * (a + s)) * be) / (y * (y + r))
        return a, y, v, D * np.log(y) + v, dphi

    return at, D


def analyse(r, rho, T, th):
    at, D = branch(r, rho, T, th)
    # duration at the threshold: v(s) crosses zero (v increases with s)
    lo, hi = None, None
    for s in np.linspace(0.02, 0.98, 25) * T:
        v = at(s)[2]
        if v <= 0:
            lo = s
        else:
            hi = s
            break
    if lo is None:
        lo = 1e-3 * T
        if at(lo)[2] > 0:
            return None
    s_hat = brentq(lambda s: at(s)[2], lo, hi, xtol=1e-13)
    y_hat = at(s_hat)[1]

    def mism(s):
        _, y, v, phi, lam = at(s)
        yL = D / lam
        return (phi - lam * y) - (D * np.log(yL) - D)

    # y_H: the tangent at y_H is also tangent to D ln y at y_L
    s_lo = s_hat
    f_lo = mism(s_lo + 1e-12 * T)
    s_hi = s_lo
    for k in range(1, 60):
        s_hi = s_hat + (T * 0.999 - s_hat) * k / 60
        if np.sign(mism(s_hi)) != np.sign(f_lo):
            break
        s_lo = s_hi
    else:
        return None
    s_H = brentq(mism, max(s_lo, s_hat + 1e-12 * T), s_hi, xtol=1e-13)
    _, y_H, v_H, phi_H, lam = at(s_H)
    y_L = D / lam
    tau_hat, tau_H = s_hat / T, s_H / T
    q_bar = tau_H * (y_hat - y_L) / (y_H - y_L)
    ss = np.linspace(s_hat, s_H, 41)
    pts = [at(s) for s in ss]
    ys = np.array([pt[1] for pt in pts])
    tau = ss / T
    monot = bool(np.all(np.diff(ys) > 0))
    slopes = np.diff(tau) / np.diff(ys)
    concave = bool(np.all(np.diff(slopes) <= 1e-9 * np.abs(slopes[:-1])))
    S = tau_H * (ys - y_L) / (y_H - y_L)
    cond = bool(np.all(S[:-1] <= tau[:-1] + 1e-12))
    gains = []
    for s, pt in zip(ss[1:-1], pts[1:-1]):
        q = s / T
        k = (y_L + q / tau_H * (y_H - y_L)) / y_L
        delta = D * (k - 1 - np.log(k)) - pt[2]
        gains.append((delta, D * (k - 1 - np.log(k))))
    gains = np.array(gains)
    rel = (gains[:, 0] / gains[:, 1]).min()
    return dict(r=r, rho=rho, T=T, theta=th, tau_hat=tau_hat, tau_H=tau_H, q_bar=q_bar,
                width=tau_H - tau_hat, monotone=monot, concave=concave,
                qbar_ok=bool(q_bar <= tau_hat), cond=cond,
                min_gain=float(gains[:, 0].min()), min_rel=float(rel))


def main(N, seed):
    rng = np.random.default_rng(seed)
    res, fail = [], 0
    while len(res) + fail < N:
        rho = float(np.exp(rng.uniform(np.log(0.003), np.log(0.15))))
        r = rho + float(np.exp(rng.uniform(np.log(0.001), np.log(0.15))))
        T = float(rng.uniform(5, 90))
        th = float(np.exp(rng.uniform(np.log(0.02), np.log(10))))
        try:
            with np.errstate(all="ignore"):
                out = analyse(r, rho, T, th)
        except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError):
            out = None
        if out is None or not np.isfinite(out["min_rel"]):
            fail += 1
        else:
            res.append(out)
        if (len(res) + fail) % 500 == 0:
            print(f"  {len(res) + fail} draws, {len(res)} solved", flush=True)
    n = len(res)
    cnt = lambda k: sum(not x[k] for x in res)
    neg = [x for x in res if x["min_rel"] < -1e-6]
    print(f"solved {n}, unsolved {fail} (seed {seed})")
    print(f"y(s) not monotone: {cnt('monotone')}")
    print(f"tau_y not concave: {cnt('concave')};  q_bar > tau_hat: {cnt('qbar_ok')};  "
          f"condition of Theorem 5(e) fails: {cnt('cond')}")
    print(f"negative gain from careers (relative < -1e-6): {len(neg)};  "
          f"smallest relative gain: {min(x['min_rel'] for x in res):.3e}")
    for x in neg[:5]:
        print("   ", {k: x[k] for k in ("r", "rho", "T", "theta", "width", "min_gain", "min_rel")})
    bad = [x for x in res if not x["cond"]]
    for x in bad[:5]:
        print("  condition fails:", {k: round(x[k], 5) for k in ("r", "rho", "T", "theta", "tau_hat",
                                                            "q_bar", "tau_H", "min_rel")})
    json.dump(dict(seed=seed, N=N, solved=n, failed=fail, results=res), open(OUT, "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         int(sys.argv[2]) if len(sys.argv) > 2 else 1)
