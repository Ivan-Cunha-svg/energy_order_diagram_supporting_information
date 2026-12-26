"""s, E_r and effect of the initial coverage for six n-alkanes on MgO(100), from the measured points of
Tait et al., J. Chem. Phys. 122, 164708 (2005), Figs. 5 and 6 (data/tait2005_fig5_fig6.csv).

The coverage left at T is the area of the curve from T to the end of the window plus the residue that has not yet left
there. The residue comes from the published parameters (Table II) and from the rate measured at the end of the window.
Check: residue + area must give the initial coverage stated by the authors.

  effect of the dose : ln r at a fixed coverage, five doses at 0.6 K/s, against the Arrhenius line of the runs at other
                       heating rates alone (another initial coverage). Layer that exchanges fast between sites: zero for
                       every dose. Isolated sites: see isolated().
  E_r                : slope of ln r against 1/T at fixed coverage: by heating rate, by dose, and jointly.
  s                  : dln r/dln theta at the same T, with both sets.

Errors from random draws: reading of the points (0.3 px), rate zero (0.35 px), T of each curve (0.05 K), the authors'
correction of T at 1 K/s or more (0.07 K per K/s common and 0.04 per curve; their correction reaches 4.5 K at 10 K/s),
residue (15 % common and 0.005 ML per curve).
Usage: python3 tait2005_curves.py     (about 10 s on four cores; also writes tait2005_curves.json)
"""
import csv, json, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
R = 8.314462e-3; HERE = Path(__file__).parent
# Tables II and IV: E0, gamma, E_def (kJ/mol), theta_def (ML), log10 nu
P = dict(CH4=(11.1, 1.53, 7.53, .124, 13.1), C2H6=(21.3, 1.46, 7.72, .126, 14.9), C3H8=(28.0, 1.40, 7.34, .146, 15.6),
         C4H10=(34.5, .566, 8.37, .101, 15.7), C6H14=(46.0, .843, 11.1, .0972, 16.0), C8H18=(62.9, .206, 12.9, .0745, 17.9))
DOSE6 = dict(CH4=.52, C2H6=.90, C3H8=.60, C4H10=.73, C6H14=.71, C8H18=.80)      # Fig. 6
Q = (.15, .2, .25, .3, .35, .4, .5, .6); QD = (.2, .25, .3, .35); NS = 300

def Epub(g, t): E0, ga, Ed, td, _ = P[g]; return E0 + ga * t + Ed * np.exp(-t / td)

def read_data():
    d = {}
    for l in csv.DictReader(open(HERE / "data/tait2005_fig5_fig6.csv")):
        d.setdefault(l["gas"], {}).setdefault((int(l["figure"]), int(l["curve"]), float(l["beta_K_s"])), []).append(
            [float(l[k]) for k in ("T_K", "rate_ML_s", "px_T_K", "px_rate_ML_s")])
    return {g: {k: np.array(v) for k, v in c.items()} for g, c in d.items()}

def residue(g, T, r):
    f = lambda x: np.log(r) - P[g][4] * np.log(10) - np.log(x) + Epub(g, x) / (R * T)
    return brentq(f, 1e-6, .6)

def build(C, g, rng=None):
    out = []; cr = rng.normal(0, .15) if rng else 0; aT = rng.normal(0, .07) if rng else 0
    for (fig, k, b), v in C.items():
        if fig == 6 and b < (.5 if g in ("CH4", "C2H6", "C3H8", "C4H10") else .3): continue
        T, r, pT, pr = v[:, 0].copy(), v[:, 1].copy(), v[0, 2], v[0, 3]; n = len(T)
        if rng:
            T += rng.normal(0, .3 * pT, n) + rng.normal(0, .05) + (b * (aT + rng.normal(0, .04)) if b >= 1 else 0)
            r += rng.normal(0, .35 * pr, n) + rng.normal(0, .35 * pr)
            o = np.argsort(T); T, r = T[o], r[o]
        res = residue(g, T[-6:].mean(), max(r[-6:].mean(), 2e-4)) * (1 + cr) + (rng.normal(0, .005) if rng else 0)
        a = np.concatenate([[0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(T))]) / b
        out.append(dict(fig=fig, b=b, T=T, r=np.maximum(r, 1e-5), th=res + a[-4] - a, tot=res + a[-4], res=res))
    return out

def at_coverage(c, q):
    """T and ln r at coverage q: parabola through the five nearest points"""
    th = c["th"]
    if not th[-6] < q < c["tot"] - .03: return None
    i = np.argsort(abs(th - q))[:5]; x = th[i] - q
    return np.polyfit(x, c["T"][i], 2)[-1], np.polyfit(x, np.log(c["r"][i]), 2)[-1]

def line(p):
    x = np.array([1 / a for a, _ in p]); s, i = np.polyfit(x, [y for _, y in p], 1); return -s * R, i, x.mean()

def measure(C):
    o = dict(E={}, dose={}); pts = lambda q, f: [e for c in C if c["fig"] in f and (e := at_coverage(c, q))]
    for q in Q:
        v = [np.nan] * 5
        try:
            pb, pd = pts(q, (6,)), pts(q, (5,)); E, _, xm = line(pb + pd); T0 = 1 / xm
            y = [(lambda t: t[1] - t[0] * xm / R)(line(pts(q + h, (5, 6)))) for h in (-.04, .04)]
            v = [line(pb)[0] if len(pb) > 2 else np.nan,
                 line(pd)[0] if len(pd) > 2 and np.ptp([a for a, _ in pd]) > .012 * T0 else np.nan,
                 E, (y[1] - y[0]) / np.log((q + .04) / (q - .04)), T0]
        except (np.linalg.LinAlgError, ValueError, TypeError): pass
        o["E"][q] = v
    for q in QD:
        pb = pts(q, (6,))
        if len(pb) < 3: o["dose"][q] = [[np.nan] * 2] * 5; continue
        E, i, _ = line(pb)
        o["dose"][q] = [[c["tot"], (e[1] - i + E / (R * e[0])) if (e := at_coverage(c, q)) else np.nan] for c in C if c["fig"] == 5]
    return o

def isolated(g, q, doses, mode, N=400):
    """The same measurement if each molecule stays on its site. Site energy = published E(theta) without the
    attraction term. mode 'random': the dose occupies all sites equally; 'strongest': the strongest first."""
    E0, _, Ed, td, ln = P[g]; x = (np.arange(N) + .5) / N; E = E0 + Ed * np.exp(-x / td)
    T0 = E0 / (R * (ln * np.log(10) + 4.2)); T = np.linspace(.75 * T0, 1.5 * T0, 2500)
    k = 10 ** ln * np.exp(-E / (R * T[:, None])); I = np.vstack([np.zeros(N), np.cumsum((k[1:] + k[:-1]) / 2 * (T[1] - T[0]), 0)])
    def point(d, b):
        n = (np.full(N, d) if mode == "random" else np.clip((d - np.arange(N) / N) * N, 0, 1)) * np.exp(-I / b); th = n.mean(1)
        j = np.searchsorted(-th, -q); j = slice(max(j - 3, 0), j + 3)
        return np.interp(-q, -th[j], T[j]), np.interp(-q, -th[j], np.log((k[j] * n[j]).mean(1)))
    E, i, _ = line([point(DOSE6[g], b) for b in ((.5, 1, 3, 5) if g in ("CH4", "C2H6", "C3H8", "C4H10") else (.3, .6, 1))])
    return [(lambda t: t[1] - i + E / (R * t[0]))(point(d, .6)) if d > q + .03 else np.nan for d in doses]

def synthetic(g, C):
    """curves of a layer with the published E(theta) (no isolated sites), on the same grid of T and the same pixel"""
    out = {}
    E0, ga, Ed, td, ln = P[g]
    for (fig, k, b), v in C.items():
        d = DOSE6[g] if fig == 6 else (1., .8, .6, .4, .25)[k - 1]
        T = np.linspace(v[0, 0] - 12, v[-1, 0], 8000); h = T[1] - T[0]; x = d; r = np.empty(len(T))
        for i, t in enumerate(T):
            r[i] = 10 ** ln * x * np.exp(-(E0 + ga * x + Ed * np.exp(-x / td)) / (R * t)); x = max(x - r[i] * h / b, 1e-9)
        w = v.copy(); w[:, 1] = np.round(np.interp(v[:, 0], T, r) / v[0, 3]) * v[0, 3]; out[fig, k, b] = w
    return out

def one(a): g, C, s = a; return measure(build(C, g, np.random.default_rng(s)))

def main():
    D = read_data(); J = {}; pr = print
    with Pool() as pool:
        for g in P:
            C0 = build(D[g], g); c = measure(C0); M = pool.map(one, [(g, D[g], s) for s in range(NS)], 10)
            f6 = [x for x in C0 if x["fig"] == 6]
            pr(f"\n{g}: initial coverage Fig. 6 (published {DOSE6[g]:.2f}):", " ".join(f"{x['b']:g} K/s {x['tot']:.2f}" for x in f6),
               "| Fig. 5 (nominal 1.0 0.8 0.6 0.4 0.2):", " ".join(f"{x['tot']:.2f}" for x in C0 if x["fig"] == 5),
               "| residue at the end of the window, Fig. 5:", "%.2f" % np.mean([x["res"] for x in C0 if x["fig"] == 5]), "ML")
            sd = lambda f: np.nanstd(np.array([f(m) for m in M], float), 0)
            J[g] = dict(E={}, dose={}, tot6=[x["tot"] for x in f6])
            pr(" theta  E_r by rate    E_r by dose    E_r joint     s            E_r + RT s")
            for q in Q:
                v = c["E"][q]; e = sd(lambda m: m["E"][q]); so = v[2] + R * v[4] * v[3]; es = sd(lambda m: m["E"][q][2] + R * m["E"][q][4] * m["E"][q][3])
                J[g]["E"][q] = [*v, so, *e, float(es)]
                pr(f"  {q:.2f}  " + "  ".join(f"{a:5.1f} +- {b:3.1f}" for a, b in zip(v[:3], e[:3])) + f"  {v[3]:5.2f} +- {e[3]:.2f}   {so:5.1f} +- {es:.1f}")
            for q in QD:
                v = np.array(c["dose"][q]); m = np.array([x["dose"][q] for x in M], float); e = np.nanstd(m[:, :, 1], 0)
                ok = np.isfinite(v[:, 1]); a, b = v[ok, 0], v[ok, 1]
                iso = {k: isolated(g, q, v[:, 0], k) for k in ("random", "strongest")}
                # difference between the smallest usable dose and the largest
                j = np.where(ok)[0]; j = (j[-1], j[0]) if len(j) > 1 else (0, 0); dif = lambda y: y[j[0]] - y[j[1]]
                ed = np.nanstd(m[:, j[0], 1] - m[:, j[1], 1])
                J[g]["dose"][q] = dict(dose=v[:, 0].tolist(), dln=v[:, 1].tolist(), err=e.tolist(), dif=dif(v[:, 1]), edif=float(ed),
                                       **{k: iso[k] for k in iso}, **{"dif_" + k: dif(iso[k]) for k in iso})
                pr(f"  dose, theta={q:.2f}:", " ".join(f"{x:.2f}:{y:+.2f}({z:.2f})" for x, y, z in zip(v[:, 0], v[:, 1], e) if np.isfinite(y)),
                   f"| smallest - largest dose {dif(v[:, 1]):+.2f} +- {ed:.2f}; isolated: random {dif(iso['random']):+.2f}, strongest first {dif(iso['strongest']):+.2f}")
            # slope of E_r against RT s between 0.2 and 0.4 ML
            def K(m):
                x, y = [R * m["E"][q][4] * m["E"][q][3] for q in Q[1:6]], [m["E"][q][2] for q in Q[1:6]]
                if not np.isfinite(x + y).all(): raise ValueError("coverage outside the window")
                return np.polyfit(x, y, 1)[0]
            ks = []
            for m in M:
                try: ks.append(-K(m))
                except ValueError: pass
            pr("  -dE_r/d(RT s), 0.20 to 0.40 ML: %.1f; 68 %% range: %.1f to %.1f" % (-K(c), *np.nanpercentile(ks, [16, 84])))
            t = measure(build(synthetic(g, D[g]), g))["E"]
            pr("  control with simulated curves (E, s measured | input):", " ".join(
                f"{q:.1f}: {t[q][2]:.1f}, {t[q][3]:.2f} | {Epub(g, q):.1f}, {1 - (P[g][1] * q - P[g][2] * q / P[g][3] * np.exp(-q / P[g][3])) / (R * t[q][4]):.2f};" for q in (.2, .3, .5)))
    (HERE / "tait2005_curves.json").write_text(json.dumps(J, default=float))

if __name__ == "__main__": main()
