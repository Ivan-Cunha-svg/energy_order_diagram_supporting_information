"""What the line asks of the data: one condition of the experiment is changed at a time and the protocol of the blind test repeated.
16 systems with an edge (fixed seed, half of them isolated sites), 6 draws of the errors for each; the limit of exchange is taken as known.
Printed: rms error of k and Emax, their mean errors, and the share of the fits with k within 0.5 and Emax within 3 %.
Usage: python3 requirements_sweep.py > requirements_sweep_output.txt   (under a minute on four cores)"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, warnings
from multiprocessing import Pool
import numpy as np
import forward as F, protocol as P

warnings.filterwarnings("ignore")          # the worst conditions leave too few points; those fits are counted as failed
ALL = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0); STD = F.BETAS; Z = dict(spec={}, betas=STD, lo=P.N_LO, hi=P.N_HI, lost=0.)
def sp(f, *names): return {a: F.SPEC[a] * f for a in (names or F.SPEC)}
CASES = [("reference", {})]
CASES += [(f"all errors x {f:g}", dict(spec=sp(f))) for f in (0.1, 2, 3, 5, 10)]
CASES += [(f"noise of the readings {100 * f * F.SPEC['white']:g} % of the peak", dict(spec=sp(f, "white"))) for f in (5, 10)]
CASES += [(f"rate zero {100 * f * F.SPEC['zero']:g} % of the peak", dict(spec=sp(f, "zero"))) for f in (3, 10)]
CASES += [(f"T of each curve {f * F.SPEC['tcurve']:g} K", dict(spec=sp(f, "tcurve"))) for f in (2.5, 5, 10)]
CASES += [(f"lag {f * F.SPEC['tlag']:g} K per K/s", dict(spec=sp(f, "tlag"))) for f in (3, 10)]
CASES += [("heating rates " + ", ".join(f"{b:g}" for b in B), dict(betas=B)) for B in (ALL, (.1, 1., 10.), (.3, 1., 3.), (.5, 1., 2.), (.1, 10.), (1., 10.), (1., 3.))]
CASES += [(f"window n = {a:g} to {b:g}", dict(lo=a, hi=b)) for a, b in ((.01, .2), (.03, .2), (.06, .2), (.1, .2), (.004, .1), (.004, .05), (.004, .4), (.2, .4))]
CASES += [(f"last {q:g} of the layer not counted", dict(lost=q)) for q in (.003, .01, .03, .1)]

def system(i):
    rng = np.random.default_rng([11, i]); s = F.draw(rng); s["regime"] = ("isolated", "equilibrium")[i % 2]
    return s, {c[0]: c for c in F.exact(s, ALL, ())}

def cut(c, q):
    b, d, T, r = c; n = np.append(np.cumsum(((r[1:] + r[:-1]) / 2 * np.diff(T))[::-1])[::-1], 0) / b; return b, d, T, np.where(n > q, r, 0.)

def one(i):
    s, C = system(i); out = []
    for j, (_, o) in enumerate(CASES):
        o = {**Z, **o}; spec = {**F.SPEC, **o["spec"]}
        for m in range(6):
            cv = F.instrument([cut(C[b], o["lost"]) for b in o["betas"]], np.random.default_rng([i, m]), spec)
            try:
                f = P.collapse(P.points(P.prepare(cv, spec)[0], o["lo"], o["hi"]), s["regime"], spec); out.append((j, f["k"] - s["k"], f["E"] - s["Emax"], s["Emax"]))
            except (ValueError, np.linalg.LinAlgError, IndexError): out.append((j, np.nan, np.nan, s["Emax"]))
    return out

if __name__ == "__main__":
    with Pool() as p: a = np.array([x for L in p.map(one, range(16), 1) for x in L])
    print(f"{'condition':46s} rms k  mean k | rms Emax  mean Emax (kJ/mol) | within the criteria"); J = []
    for j, (name, _) in enumerate(CASES):
        v = a[a[:, 0] == j]; k, E, E0 = v[:, 1], v[:, 2], v[:, 3]; q = lambda x: np.sqrt(np.nanmean(x ** 2)); ok = np.mean((abs(k) < .5) & (abs(E) < .03 * E0))
        J.append((name, q(k), np.nanmean(k), q(E), np.nanmean(E), ok)); print(f"{name:46s} {q(k):5.2f}  {np.nanmean(k):+5.2f}  | {q(E):7.2f}  {np.nanmean(E):+7.2f}            | {100 * ok:4.0f} %" + (f"   ({np.isnan(k).sum()} fits failed)" if np.isnan(k).any() else ""))
    json.dump(J, open("requirements_sweep.json", "w"), indent=0)
