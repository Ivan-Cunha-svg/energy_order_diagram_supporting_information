"""Sites with any energy, any prefactor and any weight, in the two limits: exact isotherms of the rate and curves under heating.

isolated    : n = <exp(-k t)>, k = nu exp(-E/RT) of each site
equilibrium : occupancy y = 1/(1 + k/c), one c for the whole layer; r = <k y> = c (1 - n). Detailed balance with the same sticking on
              every site, so that a site with a larger prefactor holds less at the same energy.
"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, RectBivariateSpline
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blind_test"))
import forward as F, protocol as P

R = 8.314462618e-3; T0 = 300.; EMAX, W, LNU = 100., 40., np.log(1e13)
u, _w = np.polynomial.legendre.leggauss(500); U = (u + 1) / 2; WU = _w / 2             # x = U**2 on (0, 1)


def band(k=2., top=EMAX, width=W):
    """edge at top: density of x = (top - E)/width proportional to x^(k-1)"""
    x = U * U; w = WU * U * x ** (k - 1); return top - width * x, w / w.sum()


def rates(S, T): E, l, w = S; return np.exp(l - E / (R * T)), w


def isotherm(S, T, limit, ln):
    """ln r at the coverages ln n = ln"""
    k, w = rates(S, T)
    if limit == "isolated": t = np.geomspace(1e-4 / k.max(), 80 / k.min(), 6000); y = np.exp(-np.outer(t, k)); n = y @ w; r = (y * k) @ w
    else: c = np.geomspace(k.min() * 1e-7, k.max() * 1e3, 6000); y = c[:, None] / (c[:, None] + k); n = y @ w; r = c * ((1 - y) @ w)
    g = (n > 1e-6) & (n < 1 - 1e-6); l, q = np.log(n[g]), np.log(r[g]); o = np.argsort(l); l, q = l[o], q[o]; m = np.r_[True, np.diff(l) > 1e-10]
    return CubicSpline(l[m], q[m])(ln)


def s_Er(S, limit, n, T=T0):
    l = np.log(n); d, h = .01, 1.; s = (isotherm(S, T, limit, l + d) - isotherm(S, T, limit, l - d)) / (2 * d)
    return s, -R * (isotherm(S, T + h, limit, l) - isotherm(S, T - h, limit, l)) / (1 / (T + h) - 1 / (T - h))


def ramps(S, limit):
    """the curves of the blind test (five heating rates from the full layer, three lower initial coverages), without errors"""
    E, l, w = S; t = lambda e, b, q: e / R / (q[1] + np.log(300 / b) - np.log(e / R / 300) + q[0])
    lim = lambda b: (max(min(t(e, b, (6., m)) for e, m in zip(E, l)), 20.), 1.12 * max(t(e, b, (0., m)) for e, m in zip(E, l)))
    jobs = [(b, 1.) for b in F.BETAS] + [(1., d) for d in F.DOSES]; out = []
    if limit == "equilibrium":
        a, z = lim(min(F.BETAS))[0] * .97, lim(max(F.BETAS))[1] * 1.03; TT = np.linspace(a, z, 70); L = np.linspace(np.log(1e-6), np.log(.9995), 260); M = np.array([isotherm(S, q, limit, L) for q in TT]); f = RectBivariateSpline(TT, L, M)
    for b, d in jobs:
        a, z = lim(b); T = np.arange(a, z, F.DT)
        if limit == "isolated":
            q = 4; tf = np.arange(a, z, F.DT / q); K = np.exp(l - E / (R * tf[:, None])); I = np.vstack([np.zeros(len(E)), np.cumsum((K[1:] + K[:-1]) / 2 * F.DT / q / b, 0)]); r = ((K * d * np.exp(-I)) @ w)[::q][:len(T)]
        else:
            ev = lambda x, y: y[0] - np.log(1.2e-6); ev.terminal = True
            o = solve_ivp(lambda x, y: -np.exp(np.minimum(f.ev(x, y) - y, 60)) / b, (a, z), [np.log(min(d, .999))], method="LSODA", rtol=1e-8, atol=1e-9, dense_output=True, events=ev, max_step=5)
            y = o.sol(np.minimum(T, o.t[-1]))[0]; r = np.where(T <= o.t[-1], np.exp(f.ev(T, y)), 0.)
        out.append((b, d, T, r))
    return out


DRAWS = range(12)
def reading(S, limit, seeds=DRAWS):
    """what the protocol of the blind test answers, with the errors of its instrument: one line for each draw of the errors.
    exchange (1 right, 0 undecided, -1 wrong), accepted, k, Emax, k with the window cut to n < 0.1, E_r at the lowest coverage.
    accepted: the edge is resolved by the criteria of the protocol and Emax is not below E_r at the lowest coverage by more than RT;
    the second condition is new here (the law puts Emax above every E_r of the layer in equilibrium, and at or above it at s -> 1 for isolated sites)"""
    C = ramps(S, limit); out = []
    for i in seeds:
        rng = np.random.default_rng([5, i]); a = P.analyse(F.instrument(C, rng), F.SPEC, nboot=15, rng=rng); g = a["regime"]
        E, low = a.get("E", np.nan), a.get("Er_low", np.nan)
        out.append((1 if g == limit else 0 if g == "undecided" else -1, a.get("resolved", False) and E > low - R * T0, a.get("k", np.nan), E, a.get("cut_k", np.nan), low))
    return np.array(out, float)


def quantile(S, q):
    """energy above which lies the fraction q of the sites"""
    E, _, w = S; o = np.argsort(-E); return np.interp(q, np.cumsum(w[o]), E[o])


def row(q):
    m = lambda j: f"{np.nanmean(q[:, j]):.2f} ({np.nanstd(q[:, j]):.2f})" if np.isfinite(q[:, j]).any() else "-"
    return f"{(q[:, 0] == 1).sum():2d}/{(q[:, 0] == 0).sum()}/{(q[:, 0] < 0).sum()}  {q[:, 1].sum():2.0f}/{len(q)}  k {m(2)}  cut {np.nanmean(q[:, 4]):.2f}  Emax {m(3)}  Arrhenius {np.nanmean(q[:, 5]):.1f}"
