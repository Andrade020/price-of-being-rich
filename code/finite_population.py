"""Exact quantiles of the order statistic with finitely many agents
(supplement, Section S.5)."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom
from model import P, plain, pursue, critical, wealth


def part_d():
    p = P()
    pl = plain(p)
    mh = critical(p, n=160)
    s = pursue(p, mh)
    q = 0.01
    frac = q / s["tau"]
    age = (np.arange(2_000_000) + 0.5) / 2_000_000 * p.T
    Wn = np.sort(wealth(p, 0, pl["x0"], age))
    Wp = np.empty_like(age)
    for lo, hi, W0, x0 in ((0, s["t1"], 0, s["x"][0]), (s["t1"], s["t2"], mh, s["x"][1]),
                           (s["t2"], p.T, mh, s["x"][2])):
        sel = (age >= lo) & (age < hi)
        Wp[sel] = wealth(p, W0, x0, age[sel] - lo)
    Wp.sort()
    n_age = len(age)
    # P(W >= w), with a tolerance for the piece held at M
    surv = lambda w: (frac * (n_age - np.searchsorted(Wp, w)) +
                      (1 - frac) * (n_age - np.searchsorted(Wn, w))) / n_age
    for n in (50, 500, 5000):
        k = max(int(np.ceil(q * n)), 1)
        cdf = lambda w: binom.cdf(k - 1, n, surv(w))
        out = []
        for lev in (0.1, 0.5):
            lo, hi = 0.0, 1.2 * mh
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if cdf(mid) < lev else (lo, mid)
            out.append(lo / mh)
        print(f"D) n={n}: tenth percentile={out[0]:.4f} median={out[1]:.4f} "
              f"P(below M*)={cdf(mh * (1 - 1e-9)):.4f}", flush=True)


if __name__ == "__main__":
    part_d()
