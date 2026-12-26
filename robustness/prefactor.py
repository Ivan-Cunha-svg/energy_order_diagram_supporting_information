"""Prefactor that varies from site to site: what happens to the line. Edge k = 2, Emax = 100, W = 40 kJ/mol, mean nu = 1e13 /s.

Exact results, for the power-law edge and n -> 0, in both limits:
  prefactor independent of the energy, any distribution: the line does not change (only the points move along it);
  ln nu linear in E, isokinetic temperature Ti (ln nu = const + E/RTi): E_r + k R T' s = Emax [+ k R T'], T' = T/(1 - T/Ti):
  Emax is kept and the slope gives k/(1 - T/Ti).
Part 1: the law on exact isotherms at 300 K. Part 2: reading of noisy curves by the protocol of the blind test, 12 draws of the errors.
Usage: python3 prefactor.py > prefactor_output.txt"""
import warnings
from multiprocessing import Pool
from sites import *

warnings.filterwarnings("ignore"); K = 2.; D = np.log(10.)
def make(kind, a):
    E, w = band(K); l = np.full(len(E), LNU)
    if kind == "random":                                       # normal, a = standard deviation in decades
        z, g = np.polynomial.hermite_e.hermegauss(9); return np.repeat(E, 9), np.tile(LNU + a * D * z, len(E)), np.outer(w, g / g.sum()).ravel()
    if kind == "linear": l = LNU + a * (E - EMAX) / (R * T0)    # a = 300 K / Ti
    if kind == "step": l = LNU + np.where(E > EMAX - .3 * W, a * D, 0.)   # the strongest 9 % of the sites, a decades
    return E, l, w
CASES = [("same prefactor", "random", 0.)] + [(f"random, s.d. {a:g} decade{'s' * (a > 1)}", "random", a) for a in (.5, 1, 2)] \
      + [(f"ln nu linear in E, 300 K/Ti = {a:+.1f} ({a * W / (R * T0) / D:+.1f} decades over W)", "linear", a) for a in (.1, .2, .4, -.2)] \
      + [(f"strongest 9 % of the sites, nu x 10^{a:+d}", "step", a) for a in (2, -2)]
N = np.array([.1, .03, .01, .003])

def one(a): i, lim = a; S = make(*CASES[i][1:]); return s_Er(S, lim, N), reading(S, lim), quantile(S, .001)

if __name__ == "__main__":
    jobs = [(i, l) for i in range(len(CASES)) for l in ("isolated", "equilibrium")]
    with Pool(4) as p: res = dict(zip(jobs, p.map(one, jobs, 1)))
    print("1) E_r + kRT s - Emax - (kRT if isolated), kJ/mol, at n =", N, "; T': the same with T' = T/(1 - T/Ti)")
    for (i, lim), ((s, Er), _, _) in res.items():
        a = CASES[i][2] if CASES[i][1] == "linear" else 0.; f = lambda t: Er + K * R * t * s - EMAX - (K * R * t if lim == "isolated" else 0)
        print(f"  {CASES[i][0]:62s} {lim:11s} s {np.round(s, 2)}  {np.round(f(T0) + 0., 2)}" + (f"  T': {np.round(f(T0 / (1 - a)) + 0., 2)}" if a else ""))
    print("2) noisy curves, true k = 2, Emax = 100: exchange right/undecided/wrong, edge accepted, mean (s.d.) of k and Emax, k from n < 0.1, Arrhenius at the lowest coverage")
    for (i, lim), (_, q, _) in res.items(): print(f"  {CASES[i][0]:62s} {lim:11s} {row(q)}")
    np.savez_compressed("prefactor.npz", names=[c[0] for c in CASES], q=[[res[i, l][1] for l in ("isolated", "equilibrium")] for i in range(len(CASES))], top=[res[i, "isolated"][2] for i in range(len(CASES))])
