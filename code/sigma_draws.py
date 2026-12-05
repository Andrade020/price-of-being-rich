"""Random draws with risk aversion above one.
Usage: python sigma_draws.py 300 7"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "logs", "sigma_draws.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


class E:
    def __init__(s, r, rho, T, th, sig):
        s.r, s.rho, s.T, s.th, s.sig = r, rho, T, th, sig
        s.k = (r - rho) / sig
        s.n = r - s.k
        s.v0 = s.seg(0.0, T, 0.0, 0.0)

    def seg(s, t0, L, W0, W1):
        L = np.asarray(L, dtype=float)
        with np.errstate(all="ignore"):
            ann = np.where(np.abs(s.n) < 1e-12, L, -np.expm1(-s.n * L) / s.n)
            res = W0 + (-np.expm1(-s.r * L)) / s.r - W1 * np.exp(-s.r * L)
            x0 = res / ann
            e = s.k * (1 - s.sig) - s.rho
            I = L if abs(e) < 1e-12 else np.expm1(e * L) / e
            v = np.exp(-s.rho * t0) * np.power(x0, 1 - s.sig) / (1 - s.sig) * I
        v = np.where(res > 0, v, -np.inf)
        return np.where(L <= 1e-12, 0.0, v)

    def J(s, m, t1, t2):
        mid = s.seg(t1, t2 - t1, m, m)
        last = np.where(s.T - t2 > 1e-9, s.seg(t2, np.maximum(s.T - t2, 1e-9), m, 0.0), 0.0)
        st = s.th * (np.exp(-s.rho * t1) - np.exp(-s.rho * t2)) / s.rho
        v = s.seg(0.0, t1, 0.0, m) + mid + last + st
        return np.where((t1 > 0) & (t2 > t1) & (t2 <= s.T + 1e-9), v, -np.inf)

    def best(s, m, n=160):
        tmin = np.log1p(s.r * m) / s.r
        if tmin >= s.T:
            return -np.inf, 0.0, 0.0
        t = np.linspace(tmin * 1.0005, s.T, n)
        a, b = np.meshgrid(t, t, indexing="ij")
        v = s.J(m, a, b)
        v = np.where(np.isfinite(v), v, -np.inf)
        cands = []
        # branch that stays until the end
        i = int(np.argmax(v[:, -1]))
        lo, hi = t[max(i - 1, 0)], t[min(i + 1, n - 2)]
        res = minimize_scalar(lambda u: -float(s.J(m, u, s.T)), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-11))
        cands.append((-res.fun, res.x, s.T))
        # interior branch
        vi = v[:, :-1]
        if np.isfinite(vi).any():
            i, j = np.unravel_index(int(np.argmax(vi)), vi.shape)

            def f(u):
                if not (u[1] < s.T - 1e-7):
                    return 1e30
                w = float(s.J(m, u[0], u[1]))
                return -w if np.isfinite(w) else 1e30

            r_ = minimize(f, [t[i], t[j]], method="Nelder-Mead",
                          options=dict(xatol=1e-10, fatol=1e-15, maxiter=2000, maxfev=2000))
            if r_.fun < 1e29:
                cands.append((-r_.fun, r_.x[0], r_.x[1]))
        return max(cands)


def analyse(e, npts=28):
    tt = np.linspace(0, e.T, 4001)
    x0 = (-np.expm1(-e.r * e.T)) / e.r / (-np.expm1(-e.n * e.T) / e.n)
    W = np.exp(e.r * tt) * ((-np.expm1(-e.r * tt)) / e.r - x0 * (-np.expm1(-e.n * tt) / e.n))
    w0 = W.max()
    mbar = np.expm1(e.r * e.T) / e.r
    gain = lambda m: e.best(m)[0] - e.v0
    lo, hi = w0, min(2 * w0, 0.5 * (w0 + mbar))
    it = 0
    while gain(hi) > 0 and it < 60:
        lo, hi, it = hi, min(1.5 * hi, 0.5 * (hi + mbar)), it + 1
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gain(mid) > 0 else (lo, mid)
    mh = lo
    ms = np.linspace(0.6 * w0, mh * 0.9999, npts)
    sols = [e.best(m) for m in ms]
    tau = np.array([(b - a) / e.T for _, a, b in sols])
    corner = np.array([b >= e.T - 1e-6 for _, a, b in sols])
    exit_ = np.array([b for _, a, b in sols])
    up = np.clip(np.diff(tau), 0, None)
    later = np.diff(exit_)[~corner[1:] & ~corner[:-1]]
    return dict(w0=w0, mh=mh, tau_first=tau[0], tau_last=tau[-1], rise=float(up.sum()),
                max_step_up=float(up.max()), nonmono=bool(up.max() > 1e-3),
                exit_later=bool(len(later) and later.max() > 1e-3),
                any_corner=bool(corner.any()), all_corner=bool(corner.all()),
                switch=bool(corner.any() and not corner.all()))


def main(N, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < N:
        rho = float(np.exp(rng.uniform(np.log(0.005), np.log(0.08))))
        r = rho + float(np.exp(rng.uniform(np.log(0.003), np.log(0.06))))
        T = float(rng.uniform(15, 70))
        sig = float(np.exp(rng.uniform(np.log(1.05), np.log(12))))
        e = E(r, rho, T, 1.0, sig)
        # theta on the scale of utility: relative to marginal utility times income
        th = float(np.exp(rng.uniform(np.log(0.03), np.log(3))))
        e = E(r, rho, T, th, sig)
        try:
            with np.errstate(all="ignore"):
                a = analyse(e)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
        if not np.isfinite(a["tau_last"]):
            continue
        a.update(r=r, rho=rho, T=T, theta=th, sigma=sig)
        out.append(a)
        if len(out) % 25 == 0:
            json.dump(out, open(OUT, "w"))
            nm = np.mean([x["nonmono"] for x in out])
            print(f"  {len(out)} economies; tau not monotone in {100 * nm:.1f}%", flush=True)
    json.dump(out, open(OUT, "w"))
    f = lambda k, xs: 100 * np.mean([x[k] for x in xs]) if xs else float("nan")
    print(f"N={N} seed={seed}")
    print(f"tau(M) not monotone (several lines for some q): {f('nonmono', out):.1f}%")
    print(f"interior exit later at a higher line: {f('exit_later', out):.1f}%")
    print(f"switch between leaving early and staying until the end: {f('switch', out):.1f}%")
    nm = [x for x in out if x["nonmono"]]
    if nm:
        print("width in q (sum of the rises of tau), non-monotone cases: "
              f"median={np.median([x['rise'] for x in nm]):.4f} "
              f"maximum={max(x['rise'] for x in nm):.4f}")
    for lo, hi in ((1, 2), (2, 4), (4, 12)):
        g = [x for x in out if lo <= x["sigma"] < hi]
        print(f"  sigma in [{lo},{hi}): {len(g)} economies, not monotone {f('nonmono', g):.1f}%, "
              f"later exit {f('exit_later', g):.1f}%")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50,
         int(sys.argv[2]) if len(sys.argv) > 2 else 1)
