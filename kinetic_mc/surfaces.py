"""Common to the two studies: runs in parallel, and s, E_r of the simulated layer.

The logarithm of the simulated rate minus that of the exact equilibrium curve of the same energies is a smooth function of
ln n and 1/T; a polynomial (cubic in ln n; linear and quadratic in 1/T) is fitted to it, and s and E_r at 300 K are those of the
exact curve plus the derivatives of the polynomial. Errors: standard deviation over the replicas (surface and random numbers) / sqrt(replicas)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
import kernel as K, reference as F

R = K.R; T0 = 300.; TS = (280., 300., 320.); L = 256
EDGES = np.arange(np.log(.02), np.log(.5), .05)
NS = np.array([.3, .1, .03]); LN = np.log(NS)


def depth(H): return R * T0 * np.log(max(H, 4) / 4)                  # height of the gas above the saddles, equal prefactors


def job(a):
    k, W, patch, H, w, T, rep = a[:7]; eq = len(a) > 7                 # eq: any arrangement, hops to any site, H the same at all T
    E = K.energies(k, L, max(patch, 1), np.random.default_rng([7, patch, rep]), W=W) if W else np.full(L * L, 100.)
    occ = None                                                        # from the full layer; with fast migration the past is forgotten and
    if H >= 1000 and W:                                                # the run starts from an equilibrium layer (w = 0) at n = 0.6
        mu = brentq(lambda m: (1 / (1 + np.exp((m - E) / (R * T)))).mean() - .6, 0, 200); g = np.random.default_rng([8, rep, int(T)]); occ = g.random(E.size) < 1 / (1 + np.exp((mu - E) / (R * T)))
    h = H if eq else H * np.exp(depth(H) / R * (1 / T - 1 / T0)); l, y, hops, _ = K.run(E, T, h, EDGES, 1000 * rep + int(T), w=w, mixed=eq or patch == 0, occ=occ)
    return a, l, y, hops


def simulate(jobs):
    jobs = sorted(jobs, key=lambda a: -a[3])
    with Pool(4) as p: return {a: (l, y, h) for a, l, y, h in p.imap_unordered(job, jobs, chunksize=1)}


def observables(curves, E, ln=LN):
    """curves: {T: (ln n, ln r)} of one replica -> ln r - ln r_eq, s and E_r at ln n = ln, 300 K"""
    A, y = [], []
    b = lambda l, t: np.array([l**i * t**j for j in range(3) for i in range(4) if not (j == 2 and i > 1)]).T
    c = -2.
    for T, (l, v) in curves.items():
        g = np.isfinite(v); t = 1e3 * (1 / T - 1 / T0) * np.ones(g.sum()); A.append(b(l[g] - c, t) * np.exp(l[g] / 2)[:, None]); y.append((v[g] - F.equilibrium(E, T, l[g])) * np.exp(l[g] / 2))
    q = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)[0]; f = lambda l, t: b(np.atleast_1d(l) - c, t * np.ones(np.size(l))) @ q
    d = .02; dT = 2.; e = lambda l, T: F.equilibrium(E, T, l) + f(l, 1e3 * (1 / T - 1 / T0))
    return f(ln, 0.), (e(ln + d, T0) - e(ln - d, T0)) / (2 * d), -R * (e(ln, T0 + dT) - e(ln, T0 - dT)) / (1 / (T0 + dT) - 1 / (T0 - dT))
