"""N2 on porous amorphous ice, Zubkov, Smith, Engstrom and Kay, J. Chem. Phys. 127, 184707 (2007), Fig. 9: is there an edge?

Five films of 50 to 800 ML of water, same initial coverage per adsorption site (0.37), one heating rate (0.6 K/s). If the film is in
internal equilibrium, the rate per outer area depends only on T and on the coverage theta = n/A, with A = 1 + 0.21 N the number of
sites (in ML) of a film of N ML (their relation for this angle of growth). A thicker film reaches a given theta at a higher T, so the
thickness does the work of the heating rate: at each theta, five films give five temperatures.

  data    : s = (dln r/dln theta)_T and E_r = -R (dln r/d(1/T))_theta, read together from the five films around each theta; no model
  fit     : fit of an equilibrium layer, r = nu (1 - theta) exp(-mu/RT), with an edge (Emax - E)^k for falling k, an exponential
            tail and a Gaussian
  constant: the same without the factor 1 - theta, that is, with a sticking coefficient that does not depend on the coverage, as
            the authors measured on dense amorphous ice (inset of their Fig. 1)
  interaction: the fits of constant with a mean-field interaction between the molecules as one more free parameter
  index   : the same as constant, with the generalized Pareto tail (1 + xi (E - E1)/a)^(-1/xi), which contains the edge (xi = -1/k),
            the exponential (xi = 0) and the power law (xi > 0): chi2 against xi, for the data and for made-up exponential tails
  control : made-up films with a known distribution and the same errors, read in the same way

Errors allowed for each film: temperature 0.1 K, coverage 5 %, N2 left beyond the end of the trace 50 % (1 s.d.).
Usage: python3 zubkov2007.py data | fit | constant | interaction | index | control KIND A0 A1 LOG10NU SERIES      (energies in kJ/mol)
"""
import csv, json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc
warnings.filterwarnings("ignore")

R = 8.314462618e-3; BETA = .6; ALPHA = .21; LANGMUIR = True; HERE = Path(__file__).parent
FILMS = (50, 100, 200, 400, 800); CUT = dict(zip(FILMS, (.04, .05, .05, .05, .04)))      # rate (ML/s) below which the traces merge
THETAS = (.025, .04, .06, .10, .15, .22); LOW, HIGH = .015, .30
ZERO = .0024; END = {50: .16, 800: .12}     # rate zero (ML/s) and N2 beyond the trace (ML), from the edges of the merged traces
S_T, S_THETA, S_END = .1, .05, .5

# ---- equilibrium layer: tables of ln theta(mu, T) for any distribution of site energies ----
E = np.arange(-6, 60, .05); TG = np.linspace(30., 66., 19); MU = np.arange(2, 30, .1)
FD = np.array([1 / (1 + np.exp(np.clip((MU[:, None] - E - .025) / (R * t), -60, 60))) for t in TG])

def above(kind, a):
    """fraction of the sites with an energy above E. Edge: a = (lowest energy, width); kind = ("edge", k). Pareto: ("pareto", xi)"""
    if kind[0] == "pareto" and kind[1] != 0: return np.minimum(1, np.clip(1 + kind[1] * (E - a[0]) / a[1], 1e-12, None)**(-1 / kind[1]))
    if kind[0] == "pareto": kind = "exponential"
    if kind == "exponential": return np.minimum(1, np.exp(-(E - a[0]) / a[1]))
    if kind == "Gaussian": return .5 * erfc((E - a[0]) / a[1] / 2**.5)
    return np.minimum(1, np.clip(a[0] + a[1] - E, 0, None) / a[1])**kind[1]

def table(kind, a): return np.log(FD @ (-np.diff(above(kind, a), append=0.)) + 1e-300)

def ln_rate(kind, a, lnnu, x, T, omega=0.):
    """ln r (ML/s per outer area) at ln theta = x. omega: mean-field interaction, the energy of every molecule rises by omega theta (attraction, > 0)"""
    q = np.array([np.interp(-x, -row, MU) for row in table(kind, a)])
    j = np.clip(np.searchsorted(TG, T) - 1, 0, len(TG) - 2); w = (T - TG[j]) / (TG[1] - TG[0]); i = np.arange(len(T))
    return lnnu + LANGMUIR * np.log1p(-np.exp(np.minimum(x, -.01))) - (q[j, i] * (1 - w) + q[j + 1, i] * w + omega * np.exp(x)) / (R * T)

# ---- reading of the films ----
def film(T, r, N, end):
    """falling side above CUT: T, r, amount left n, sites A, amount beyond the trace (log-linear run-out where it was not measured)"""
    o = np.r_[True, np.diff(T) > 0]; T, r = T[o], r[o]; p = r.argmax(); i = np.arange(len(T))
    j = np.where((i >= p) & (r < CUT[N]))[0]; j = j[0] if len(j) else len(T); m = (i < j) & (i >= p) & (r < 3 * CUT[N])
    b, a = np.polyfit(T[m], np.log(r[m]), 1); end = np.exp(a + b * T[j - 1]) / (-b) / BETA if end is None else end; T, r = T[:j], r[:j]
    return T, r, np.append(np.cumsum(((r[1:] + r[:-1]) / 2 * np.diff(T) / BETA)[::-1])[::-1], 0) + end, 1 + ALPHA * N, end

def points(films, step=.12):
    """rows: film, T, ln r, ln theta, error of ln r, share of n that lies beyond the trace"""
    P = []
    for i, N in enumerate(FILMS):
        T, r, n, A, end = films[N]; l = np.log(n / A); g = np.arange(np.log(HIGH), np.log(max(LOW, 2.5 * end / A)), -step)
        for x in g[(g > l.min() + .02) & (g < l.max() - .02)]:
            m = abs(l - x) < .1; m = m if m.sum() >= 4 else np.argsort(abs(l - x))[:4]
            y = np.polyval(np.polyfit(l[m] - x, np.log(r[m]), 1), 0); P.append((i, np.interp(-x, -l, T), y, x, np.hypot(.03, .003 / np.exp(y)), end / A / np.exp(x)))
    return np.array(P).T

def measured():
    C = {N: [] for N in FILMS}
    for l in csv.DictReader(open(HERE / "data/zubkov2007_fig9.csv")): C[int(l["film_ML"])].append((float(l["T_K"]), float(l["rate_ML_s"])))
    return {N: film(*(np.array(C[N]).T - np.array([[0], [ZERO]])), N, END.get(N)) for N in FILMS}

def plane(P, h=.45):
    """T0, RT s and E_r at each theta: ln r on ln theta and 1/T (quadratic in ln theta, slope in 1/T free to vary), within +-h of ln theta"""
    i, T, y, x, *_ = P; out = []
    for th in THETAS:
        d = x - np.log(th); m = abs(d) < h
        if len(set(i[m])) < 4: out.append((np.nan,) * 3); continue
        d = d[m]; T0 = 1 / np.mean(1 / T[m]); b = -(1 / T[m] - 1 / T0) / R
        p = np.linalg.lstsq(np.c_[np.ones(len(d)), d, b, d * d, d * b], y[m], rcond=None)[0]; out.append((T0, R * T0 * p[1], p[2]))
    return np.array(out)

def fit(P, kind, starts, omega=False):
    """omega: with the mean-field interaction as one more free parameter, the last of the vector"""
    i, T, y, x, e, f = P; i = i.astype(int); scale = np.r_[1, 1, 2, np.full(5, .1), np.full(5, .05), np.full(5, .5), np.full(int(omega), 1.)]
    def res(q):
        shift = q[8:13][i] + np.log1p(np.clip(f * q[13:18][i], -.6, 2))
        return np.r_[(y - ln_rate(kind, (q[0], abs(q[1]) + .05), q[2], x + shift, T + q[3:8][i], q[18] if omega else 0.)) / e, q[3:8] / S_T, q[8:13] / S_THETA, q[13:18] / S_END]
    best = min((least_squares(res, s if len(s) >= 18 else np.r_[s, np.zeros(15)], max_nfev=30, x_scale=scale) for s in starts), key=lambda s: s.cost)
    s = least_squares(res, best.x, max_nfev=80, x_scale=scale); return s if s.cost < best.cost else best

def made(kind, a, lnnu, rng, noise=True):
    """made-up films of the same thicknesses, started at theta = 0.37, traced from 35.4 K"""
    Tf = np.arange(30, 64, .05); th = table(kind, a); j = np.clip(np.searchsorted(TG, Tf) - 1, 0, len(TG) - 2); w = (Tf - TG[j]) / (TG[1] - TG[0]); C = {}
    for N in FILMS:
        A = 1 + ALPHA * N; x = np.log(.37); r = []
        for m, T in enumerate(Tf):
            mu = (1 - w[m]) * np.interp(-x, -th[j[m]], MU) + w[m] * np.interp(-x, -th[j[m] + 1], MU); v = np.exp(lnnu + np.log1p(-np.exp(x)) - mu / (R * T))
            r.append(v); c = v / A / BETA * .05 / np.exp(x); x = max(x - c / (1 + c / 2), -25)
        r = np.array(r); t = Tf.copy(); i = np.where((np.arange(len(r)) > r.argmax()) & (r < CUT[N]))[0][0]; end = r[i:].sum() * .05 / BETA
        if noise:
            r = r * np.exp(rng.normal(0, .05)) + rng.normal(0, .002) + np.convolve(rng.normal(0, .002, len(r)), np.ones(5) / 5**.5, "same")
            t = t + rng.normal(0, S_T); end *= np.exp(rng.normal(0, .3))
        m = t > 35.4; C[N] = film(t[m], r[m], N, end if N in END else None)
    return C

STARTS = {"exponential": [(8.5 + (l - 32) * .36, w, l) for w in (1.2, 1.6) for l in (28., 32., 36.)], "Gaussian": [(c + (l - 32) * .36, w, l) for c, w in ((8., 2.), (5., 3.5), (1., 5.)) for l in (28., 32., 36.)]}
def edges(P, ks=(16, 11, 8, 6, 5, 4, 3, 2.6, 2, 1.5, 1), first=None):
    """edge of exponent k, from high k (close to an exponential) down, each started from the one before with the same local slope"""
    out = {}; q = first
    for k in ks:
        starts = [(8.5 + (l - 32) * .36, w, l) for w in (4.5 + k, 8. + 1.5 * k) for l in (28., 32., 36.)] if q is None else []
        if q is not None:
            kp, v = q; u = v.copy(); u[1] = abs(v[1]) * (k + 2) / (kp + 2); starts = [u, v] + [(8.5, 5. + k, 32.)]
        s = fit(P, ("edge", k), starts); q = (k, s.x); out[k] = s
    return out
XI = (-.125, -.09, -.06, -.03, 0., .03, .06, .09, .125, .2)
def profile(P):
    """constant sticking: chi2 of the Pareto tail at each xi, from 0 outwards, each fit started from its neighbour; xi at the minimum of
    a parabola through the lowest three"""
    global LANGMUIR
    LANGMUIR = False; c = {0.: fit(P, ("pareto", 0.), STARTS["exponential"])}
    for side in ([x for x in XI if x > 0], [x for x in XI[::-1] if x < 0]):
        q = c[0.].x
        for x in side: c[x] = fit(P, ("pareto", x), [q] + STARTS["exponential"][::2]); q = c[x].x
    v = np.array([2 * c[x].cost for x in XI]); i = np.clip(v.argmin(), 1, len(XI) - 2); p = np.polyfit(XI[i - 1:i + 2], v[i - 1:i + 2], 2); return v, -p[1] / 2 / p[0], c
def made_up_index(q, seed):
    global LANGMUIR
    LANGMUIR = False; return profile(points(made("exponential", (q[0], abs(q[1]) + .05), q[2], np.random.default_rng(seed))))[:2]
def with_interaction(a):
    """constant sticking, omega free, started at omega = w: the exponential and the Gaussian, or the edges from high k down, each started
    from the one before"""
    global LANGMUIR
    kinds, w = a; LANGMUIR = False; P = points(measured()); old = json.load(open(HERE / "zubkov2007_fits_constant_sticking.json")); out = {}; q = None
    for k in kinds:
        name = k if isinstance(k, str) else f"edge {k:g}"; starts = [np.r_[np.array(old[name]), w]]
        if isinstance(k, str): starts += [np.r_[v, np.zeros(15), w] for v in STARTS[k][::2]]
        else: starts += [np.r_[6., (k + 2) * 1.2, 26., np.zeros(15), w]] + ([] if q is None else [q[1], np.r_[q[1][0], abs(q[1][1]) * (k + 2) / (q[0] + 2), q[1][2:]]])
        s = fit(P, k if isinstance(k, str) else ("edge", k), starts, omega=True); out[name] = s; q = None if isinstance(k, str) else (k, s.x)
    return out
def show(s, name, n):
    q = s.x; return f"{name:12s} chi2 {2 * s.cost:7.1f} ({n} points)  energies {q[0]:.2f}, {abs(q[1]) + .05:.2f}  log10 nu {q[2] / np.log(10):.2f}  largest shifts: T {abs(q[3:8]).max():.2f} K, ln theta {abs(q[8:13]).max():.2f}"

if __name__ == "__main__":
    job = sys.argv[1]; row = lambda L: "  ".join(f"{a[1]:5.2f}/{a[2]:5.2f}" for a in L); np.set_printoptions(linewidth=170, suppress=True)
    if job in ("data", "fit", "constant"):
        C = measured(); P = points(C)
    if job == "data":
        rng = np.random.default_rng(3); L = plane(P); i = P[0].astype(int); B = []
        for _ in range(400):
            Q = P.copy(); Q[1] += rng.normal(0, S_T, 5)[i]; Q[2] += rng.normal(0, .05, 5)[i]
            Q[3] += np.log1p(np.clip(P[5] * rng.normal(0, .4, 5)[i], -.6, 2)) + rng.normal(0, S_THETA, 5)[i]; B.append(plane(Q))
        B = np.array(B); s = lambda c: np.nanstd(B[..., c], 0)
        print("theta      ", np.array(THETAS)); print("T0 (K)     ", np.round(L[:, 0], 1)); print("s          ", np.round(L[:, 1] / R / L[:, 0], 2))
        print("RT s       ", np.round(L[:, 1], 2), " s.d.", np.round(s(1), 2)); print("E_r        ", np.round(L[:, 2], 2), " s.d.", np.round(s(2), 2))
        d = B[..., 1][:, 0] - B[..., 1][:, -1]; g = B[..., 2][:, 0] - B[..., 2][:, -1]
        print(f"from theta = {THETAS[-1]} to {THETAS[0]}: RT s changes by {L[0, 1] - L[-1, 1]:+.2f} +- {np.nanstd(d):.2f} and E_r by {L[0, 2] - L[-1, 2]:+.2f} +- {np.nanstd(g):.2f} kJ/mol")
        V = [np.cov(b[np.isfinite(b).all(1)].T) for b in (B[:, j, 1:] for j in range(len(THETAS)))]
        print("correlation of the errors of RT s and E_r at each theta", np.round([c[0, 1] / (c[0, 0] * c[1, 1]) ** .5 for c in V], 2),
              "\n  long axis of the errors, dE_r/d(RT s)", np.round([U[1, 1] / U[0, 1] for U in (np.linalg.eigh(c)[1] for c in V)], 0))
        for k in (1, 2, 2.6, 4): print(f"  an edge with k = {k} asks for RT s to change by {-(L[0, 2] - L[-1, 2]) / k:+.2f} for this E_r")
        for th in (.03, .05, .1, .2, .3):
            u = [(1 / np.interp(-np.log(th), -P[3][i == f], P[1][i == f]), np.interp(-np.log(th), -P[3][i == f], P[2][i == f])) for f in range(5) if P[3][i == f].min() <= np.log(th) + .02 and P[3][i == f].max() >= np.log(th) - .02]
            u = np.array(u); b, a = np.polyfit(u[:, 0], u[:, 1], 1); print(f"Arrhenius at theta = {th}: {len(u)} films, {1 / u[:, 0].max():.1f} to {1 / u[:, 0].min():.1f} K, E_r = {-R * b:.1f} kJ/mol, rms of ln r {np.std(u[:, 1] - a - b * u[:, 0]):.3f}")
        json.dump(dict(theta=THETAS, T0=L[:, 0].tolist(), RTs=L[:, 1].tolist(), Er=L[:, 2].tolist(), sd_RTs=s(1).tolist(), sd_Er=s(2).tolist(), points=P[:4].tolist()), open(HERE / "zubkov2007_reading.json", "w"))
    if job in ("fit", "constant"):
        LANGMUIR = job == "fit"; n = P.shape[1]; out = {"chi2": {}}
        for kind in ("exponential", "Gaussian"): s = fit(P, kind, STARTS[kind]); out[kind] = s.x.tolist(); out["chi2"][kind] = 2 * s.cost; print(show(s, kind, n), flush=True)
        for k, s in edges(P).items(): out[f"edge {k:g}"] = s.x.tolist(); out["chi2"][f"edge {k:g}"] = 2 * s.cost; print(show(s, f"edge k={k:g}", n) + f"  Emax {s.x[0] + abs(s.x[1]) + .05:.1f}", flush=True)
        json.dump(out, open(HERE / ("zubkov2007_fits.json" if LANGMUIR else "zubkov2007_fits_constant_sticking.json"), "w"))
    if job == "interaction":
        from multiprocessing import Pool
        with Pool() as pool: L = pool.map(with_interaction, [(c, w) for c in (("exponential",), ("Gaussian",), (16, 11, 8, 6, 5, 4, 3, 2.6, 2, 1.5, 1)) for w in (0., 2., 5., 10.)], 1)
        out = {"chi2": {}}
        for kind in dict.fromkeys(k for l in L for k in l):
            s = min((l[kind] for l in L if kind in l), key=lambda s: s.cost)
            print(show(s, kind, points(measured()).shape[1]) + f"  omega {s.x[18]:+.2f}" + (f"  Emax {s.x[0] + abs(s.x[1]) + .05:.1f}" if "edge" in kind else "")); out[kind] = s.x.tolist(); out["chi2"][kind] = 2 * s.cost
        json.dump(out, open(HERE / "zubkov2007_fits_interaction.json", "w"))
    if job == "index":
        from multiprocessing import Pool
        P = points(measured()); v, best, c = profile(P); q = c[0.].x; print("xi        ", XI, "\nchi2, data", np.round(v, 1), f" lowest at xi = {best:+.3f}", flush=True)
        for x in XI: print(show(c[x], f"xi={x:+.3f}", P.shape[1]))
        with Pool() as pool: M = pool.starmap(made_up_index, [(q[:3].tolist(), seed) for seed in range(16)])
        for w, b in M: print("made-up, xi = 0", np.round(w, 1), f"{b:+.3f}")
        L = [b for _, b in M]; print(f"made-up films: xi read {np.mean(L):+.3f}, s.d. {np.std(L, ddof=1):.3f}")
    if job == "control":
        kind = sys.argv[2]; kind = ("edge", float(kind[4:])) if kind.startswith("edge") else kind; a = tuple(map(float, sys.argv[3:5])); ln = float(sys.argv[5]) * np.log(10); rng = np.random.default_rng(5)
        print(kind, a, "exact curves, RT s/E_r:", row(plane(points(made(kind, a, ln, rng, False))))); L = []; W = []
        for _ in range(int(sys.argv[6])):
            P = points(made(kind, a, ln, rng)); L.append(plane(P)); W.append([2 * fit(P, "exponential", STARTS["exponential"][::2]).cost] + [2 * s.cost for s in edges(P, (8, 2.6, 1)).values()] + [2 * fit(P, "Gaussian", STARTS["Gaussian"]).cost])
        print("   with errors, mean      :", row(np.nanmean(L, 0)), "\n   s.d. RT s", np.round(np.nanstd(L, 0)[:, 1], 2), " E_r", np.round(np.nanstd(L, 0)[:, 2], 2))
        print("   chi2 of the fits: exponential, edge k = 8, 2.6, 1, Gaussian (one row a series)", np.round(W, 0).astype(int).tolist())
