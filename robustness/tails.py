"""Distributions of site energies without a power-law edge: what the line reads, and whether the protocol notices.

All with nu = 1e13 /s. k_local = -dE_r/d(RT s), the slope of the diagram between neighbouring coverages at 300 K: constant for a power-law edge.
Reading of noisy curves by the protocol of the blind test, 12 draws of the errors. Also given: Emax read minus the energy above which
lies 0.1 % of the sites.
Usage: python3 tails.py > tails_output.txt"""
import warnings
from multiprocessing import Pool
from sites import *

warnings.filterwarnings("ignore")
def grid(f, lo, hi, m=900): E = np.linspace(lo, hi, m); w = f(E); return E, w / w.sum()
def mix(*parts): return np.concatenate([p[0] for _, p in parts]), np.concatenate([a * p[1] for a, p in parts])
point = lambda E: (np.array([E]), np.array([1.]))
CASES = [
    ("power-law edge, k = 2 (reference)", lambda: band(2.)),
    ("power-law edge, k = 1", lambda: band(1.)),
    ("Gaussian, s.d. 5 kJ/mol", lambda: grid(lambda E: np.exp(-((E - 80) / 5) ** 2 / 2), 58, 107)),
    ("Gaussian, s.d. 8 kJ/mol", lambda: grid(lambda E: np.exp(-((E - 75) / 8) ** 2 / 2), 40, 118)),
    ("Gaussian, s.d. 8, cut at +1 s.d.", lambda: grid(lambda E: np.exp(-((E - 75) / 8) ** 2 / 2), 40, 83)),
    ("Gaussian, s.d. 8, cut at +2 s.d.", lambda: grid(lambda E: np.exp(-((E - 75) / 8) ** 2 / 2), 40, 91)),
    ("exponential tail, 5 kJ/mol (Freundlich)", lambda: grid(lambda E: np.exp(-(E - 70) / 5), 70, 135)),
    ("soft edge, exp(-0.3/x), x = (Emax - E)/W", lambda: (lambda x: (100 - 40 * x, np.exp(-.3 / x) / np.exp(-.3 / x).sum()))((np.arange(900) + .5) / 900)),
    ("k = 2 edge and 0.3 % of defects 15 kJ/mol above", lambda: mix((.997, band(2.)), (.003, point(115.)))),
    ("k = 2 edge and 1 % of defects 15 kJ/mol above", lambda: mix((.99, band(2.)), (.01, point(115.)))),
    ("k = 2 edge and 5 % of defects 15 kJ/mol above", lambda: mix((.95, band(2.)), (.05, point(115.)))),
    ("k = 2 edge and 20 % of the sites at 115", lambda: mix((.8, band(2.)), (.2, point(115.)))),
    ("two bands, k = 2, edges at 100 (80 %) and 115 (20 %, W = 10)", lambda: mix((.8, band(2.)), (.2, band(2., 115., 10.)))),
    ("four energies, 70, 80, 90, 100", lambda: mix(*[(.25, point(e)) for e in (70., 80., 90., 100.)])),
]
N = np.array([.2, .1, .05, .02, .01, .005])

def one(a): i, lim = a; E, w = CASES[i][1](); S = (E, np.full(len(E), LNU), w); return s_Er(S, lim, N), reading(S, lim), quantile(S, .001)

if __name__ == "__main__":
    jobs = [(i, l) for i in range(len(CASES)) for l in ("isolated", "equilibrium")]
    with Pool(4) as p: res = dict(zip(jobs, p.map(one, jobs, 1)))
    print("1) exact isotherms at 300 K, n =", N)
    for (i, lim), ((s, Er), _, _) in res.items(): print(f"  {CASES[i][0]:62s} {lim:11s} s {np.round(s, 2)}  E_r {np.round(Er, 1)}  k_local {np.round(-np.diff(Er) / (R * T0 * np.diff(s)), 1)}")
    print("2) noisy curves: exchange right/undecided/wrong, edge accepted, mean (s.d.) of k and Emax, k from n < 0.1, Arrhenius at the lowest coverage; Emax read - E(0.1 %)")
    for (i, lim), (_, q, top) in res.items(): print(f"  {CASES[i][0]:62s} {lim:11s} {row(q)}  {np.nanmean(q[:, 3]) - top:+.1f}")
    np.savez_compressed("tails.npz", names=[c[0] for c in CASES], q=[[res[i, l][1] for l in ("isolated", "equilibrium")] for i in range(len(CASES))], top=[res[i, "isolated"][2] for i in range(len(CASES))])
