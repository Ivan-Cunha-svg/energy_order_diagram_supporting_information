"""Finite migration without memory of the place (each hop to any site): exact curves, k = 1, 2, 3, Emax = 100, W = 40 kJ/mol, 300 K.

phi     = [ln r - ln r(isolated)] / [ln r(equilibrium) - ln r(isolated)] at fixed n
residue = (E_r + kRT s - Emax)/kRT: 1 for isolated sites, 0 for internal equilibrium, for n -> 0
first with H equal at all temperatures, then with H = H0 exp(D/RT), equal prefactors (D = RT ln(H/4) at 300 K). The difference is
-D (d ln r/d ln H) at fixed n and T: migration that becomes less effective on heating lowers E_r.
Writes exact_exchange.npz (k = 2) for the figure."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
from surfaces import *

NLO = np.array([.3, .1, .03, .01]); l = np.log(NLO); HS = (1, 3, 10, 30, 100, 300, 1000, 1e4, 1e5)


def one(a):
    k, H = a; x = ((np.arange(200000) + .5) / 2e5) ** (1 / k); E = 100 - 40 * x; d, dT = .02, 3.
    f = lambda T, l, D: F.exchange(E, T, H * np.exp(D / R * (1 / T - 1 / T0)), l)
    v = f(T0, np.r_[l, l + d, l - d], 0).reshape(3, -1); s = (v[1] - v[2]) / (2 * d); i = F.isolated(E, T0, l); out = [(v[0] - i) / (F.equilibrium(E, T0, l) - i), s]
    for D in (0., depth(H)):
        Er = -R * (f(T0 + dT, l, D) - f(T0 - dT, l, D)) / (1 / (T0 + dT) - 1 / (T0 - dT)); out.append((Er + k * R * T0 * s - 100) / (k * R * T0))
    return np.array(out)


if __name__ == "__main__":
    jobs = [(k, H) for k in (1, 2, 3) for H in HS]
    with Pool(4) as p: res = dict(zip(jobs, p.map(one, jobs, chunksize=1)))
    print("n =", NLO)
    for (k, H), q in res.items(): print("k=%d H=%-7g phi %s  s %s  residue, H constant %s  equal prefactors %s" % (k, H, *[np.round(v, 2) for v in q]))
    np.savez("exact_exchange.npz", H=HS, values=np.array([res[2, H] for H in HS]), NS=NLO)
