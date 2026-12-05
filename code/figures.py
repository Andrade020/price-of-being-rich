"""Equilibrium computations and the two figures of the paper."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad
from model import P, plain, pursue, critical, wealth, disc

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
OUT = os.path.join(HERE, "..", "logs", "figures.json")
os.makedirs(FIG, exist_ok=True)

p = P()
pl = plain(p)
V0 = pl["V"]
D = disc(p, 0.0, p.T)
mh = critical(p)
sh = pursue(p, mh)


def v(m):
    return pursue(p, m)["V"] - V0


def tau(m):
    return pursue(p, m)["tau"]


res = dict(params=dict(r=p.r, rho=p.rho, T=p.T, theta=p.theta),
           plain=dict(V=V0, Wmax=pl["Wmax"], t_peak=pl["tpk"]),
           m_hat=mh, at_m_hat=dict(t1=sh["t1"], t2=sh["t2"], tau=sh["tau"]))
K = p.r * mh + 1
a1, a2, a3 = sh["x"]
res["jumps_at_m_hat"] = dict(
    x_before_entry=a1 * np.exp(p.g * sh["t1"]), x_after_entry=a2,
    x_before_exit=a2 * np.exp(p.g * (sh["t2"] - sh["t1"])), x_after_exit=a3, K=K)
res["dissipation_log_points"] = p.theta * disc(p, sh["t1"], sh["t2"]) / D
res["dissipation_consumption_cut"] = -np.expm1(-res["dissipation_log_points"])
res["m_hat_over_Wmax"] = mh / pl["Wmax"]
res["plain_x"] = dict(at_entry=pl["x0"] * np.exp(p.g * sh["t1"]),
                      at_exit=pl["x0"] * np.exp(p.g * sh["t2"]))

# ---------------- table of tau(m) -------------------------------------------
ms = np.concatenate([np.linspace(0.25, 6, 24), np.linspace(6.5, mh, 48)])
sols = [pursue(p, m) for m in ms]
res["curve"] = [dict(m=float(m), t1=s["t1"], t2=s["t2"], tau=s["tau"], gain=s["V"] - V0)
                for m, s in zip(ms, sols)]
assert np.all(np.diff([s["tau"] for s in sols]) < 1e-6), "tau is not decreasing"

# ---------------- Pareto: closed form against numerical solution --------------
alpha, z0 = 2.0, 1.0


def N_pareto(M):
    """mass of person-time above M: int_{z >= M/m_hat} tau(M/z) dF(z)"""
    lo = max(z0, M / mh)
    f = lambda z: tau(M / z) * alpha * z0 ** alpha * z ** (-alpha - 1)
    # change of variable u = (lo/z)^alpha on (0,1]
    g = lambda u: tau(M / (lo * u ** (-1 / alpha)))
    nodes, w = np.polynomial.legendre.leggauss(40)
    u = 0.5 * (nodes + 1)
    return (z0 / lo) ** alpha * 0.5 * sum(wi * g(ui) for wi, ui in zip(w, u))


nodes, w = np.polynomial.legendre.leggauss(40)
u = 0.5 * (nodes + 1)                       # m = m_hat * u^(1/alpha)
A = mh ** alpha * 0.5 * sum(wi * tau(mh * ui ** (1 / alpha)) for wi, ui in zip(w, u))
res["pareto"] = dict(alpha=alpha, A=A, q_max_closed_form=A / mh ** alpha, cases=[])
for q in (0.001, 0.01, 0.05):
    M_closed = z0 * (A / q) ** (1 / alpha)
    M_num = brentq(lambda M: N_pareto(M) - q, mh * z0 * 1.0001, 100 * M_closed, xtol=1e-8)
    res["pareto"]["cases"].append(dict(q=q, M_closed=M_closed, M_numeric=M_num,
                                       cutoff_income=M_closed / mh))
    print(f"Pareto q={q}: M closed form={M_closed:.4f} numerical={M_num:.4f}", flush=True)

# ---------------- risky careers (fair lottery over z) ---------------
# value up to constants, in y = z / M:  f(y) = D log y + max(0, v(1/y))
y_hat = 1 / mh


def f(y):
    return D * np.log(y) + (max(0.0, v(1 / y)) if y > y_hat else 0.0)


def support(slope):
    """max_{y > y_hat} f(y) - slope*y"""
    o = minimize_scalar(lambda ly: -(f(np.exp(ly)) - slope * np.exp(ly)),
                        bounds=(np.log(y_hat), np.log(y_hat * 60)), method="bounded",
                        options=dict(xatol=1e-10))
    return -o.fun, np.exp(o.x)


def mismatch(slope):
    low = D * np.log(D / slope) - D          # max D log y - slope*y, at y_L = D/slope
    return support(slope)[0] - low


ys = np.exp(np.linspace(np.log(y_hat * 0.15), np.log(y_hat * 40), 700))
fs = np.array([f(y) for y in ys])
hull = []
for pt in zip(ys, fs):
    while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (pt[1] - hull[-2][1])
                              - (hull[-1][1] - hull[-2][1]) * (pt[0] - hull[-2][0])) >= 0:
        hull.pop()
    hull.append(pt)
gaps = [(hull[i][0], hull[i + 1][0]) for i in range(len(hull) - 1)
        if np.searchsorted(ys, hull[i + 1][0]) - np.searchsorted(ys, hull[i][0]) > 3]
res["hull_gaps_grid"] = [[float(a / y_hat), float(b / y_hat)] for a, b in gaps]
bridge = [g for g in gaps if g[0] < y_hat < g[1]][0]
s0 = D / bridge[0]
slope = brentq(mismatch, 0.7 * s0, 1.4 * s0, xtol=1e-12)
yL, yH = D / slope, support(slope)[1]
tauH = tau(1 / yH)
p_bar = (y_hat - yL) / (yH - yL)
q_bar = p_bar * tauH                       # per unit mass of the type
res["careers"] = dict(y_L=yL, y_hat=y_hat, y_H=yH, tau_H=tauH, p_bar=p_bar, q_bar=q_bar,
                      tau_hat=sh["tau"], cases=[])
for share in (0.02, 0.1, 0.25, 0.5, 0.75, 0.95):
    q = share * min(sh["tau"], tauH)       # q/s
    pw = q / tauH
    y_star = yL + pw * (yH - yL)           # z / M_lot
    M_lot, M_no = 1 / y_star, mh
    hull_val = f(yL) + slope * (y_star - yL)
    gain_w = hull_val - D * np.log(y_star)
    res["careers"]["cases"].append(dict(q_over_s=q, win_prob=pw, M_with=M_lot, M_without=M_no,
                                        line_ratio=M_lot / M_no,
                                        welfare_gain_consumption_equiv=float(np.expm1(gain_w / D))))
    print(f"q/s={q:.4f}: p={pw:.3f} M_with/M_without={M_lot/M_no:.3f} "
          f"consumption-equivalent gain={np.expm1(gain_w/D):.4f}", flush=True)
res["careers"]["line_ratio_limit"] = y_hat / yL
res["careers"]["y_L_over_y_hat"] = yL / y_hat
res["careers"]["y_H_over_y_hat"] = yH / y_hat
json.dump(res, open(OUT, "w"), indent=2, default=float)
print(json.dumps({k: res[k] for k in ("m_hat", "at_m_hat", "jumps_at_m_hat",
                                      "dissipation_log_points", "hull_gaps_grid")}, indent=1))
print("careers", {k: res["careers"][k] for k in ("y_L", "y_hat", "y_H", "tau_H", "p_bar", "q_bar")})

# ---------------- figures -----------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
m = 0.8 * mh
s = pursue(p, m)
a1, a2, a3 = s["x"]
segs = [(0.0, s["t1"], 0.0, a1), (s["t1"], s["t2"], m, a2), (s["t2"], p.T, m, a3)]
t_all = np.linspace(0, p.T, 600)
ax[0].plot(t_all, wealth(p, 0, pl["x0"], t_all), "0.6", ls="--", label="plain path")
for k, (a, b, W0, x0) in enumerate(segs):
    t = np.linspace(a, b, 300)
    ax[0].plot(t, wealth(p, W0, x0, t - a), "k", label="pursuer" if k == 0 else None)
    ax[1].plot(t, x0 * np.exp(p.g * (t - a)), "k")
ax[0].axhline(m, color="0.3", lw=0.6, ls=":")
ax[0].set_ylabel("wealth / income")
ax[1].plot(t_all, pl["x0"] * np.exp(p.g * t_all), "0.6", ls="--")
ax[1].axhline(p.r * m + 1, color="0.3", lw=0.6, ls=":")
ax[1].set_yscale("log")
ax[1].set_ylabel("consumption")
for a_ in ax:
    a_.set_xlabel("years since entry")
ax[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "path.pdf"))
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
ax[0].plot(ms, [s["tau"] for s in sols], "k")
ax[0].plot([mh, mh * 1.15], [0, 0], "k")
ax[0].plot([mh, mh], [0, sh["tau"]], "k", lw=0.8, ls=":")
ax[0].set_xlabel("line / income, m")
ax[0].set_ylabel("share of life above the line")
yy = ys[(ys > y_hat * 0.2) & (ys < y_hat * 6)]
base = lambda y: np.array([f(t) for t in y]) - (f(yL) + slope * (y - yL))
ax[1].plot(yy / y_hat, base(yy), "k", label="value")
ax[1].axhline(0, color="0.5", ls="--", label="line through the contacts")
ax[1].axvline(1, color="0.3", lw=0.6, ls=":")
ax[1].set_ylim(-3, 0.4)
ax[1].set_xlabel(r"income relative to the cutoff, $z\hat m/M$")
ax[1].set_ylabel("value minus tangent line")
ax[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "demand_careers.pdf"))
plt.close(fig)
