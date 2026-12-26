"""Training systems (fixed seed), used to set the window, the floors of the errors and the rule for "no edge resolved" before
the blind systems were drawn. Usage: python3 train.py   (about 20 s on four cores)"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
import forward as F, protocol as P

def one(i):
    rng = np.random.default_rng([7, i]); s = F.draw(rng, "edge" if i < 48 else "gauss")
    return s, P.analyse(F.instrument(F.exact(s), rng), F.SPEC, rng=np.random.default_rng(i))

def table(L):
    """truth against answer, then the summary of errors"""
    print("kind   regime  read as | k: true  read   +-  | Emax: true   read   +-  | resolved | E_r at lowest n")
    e, dec = [], []
    for s, o in L:
        if o["regime"] == "undecided": print(f"{s['kind']:6s} {s['regime'][:4]:6s}  undecided"); continue
        g = s["kind"] == "gauss"; dec.append((g, o["resolved"]))
        print(f"{s['kind']:6s} {s['regime'][:4]:6s}  {o['regime'][:4]:7s} |  {'   -' if g else format(s['k'], '4.2f')}  {o['k']:5.2f} {o['sk']:5.2f} |  {s['Emax']:9.1f}  {o['E']:6.1f} {o['sE']:5.1f} | {'yes' if o['resolved'] else 'no ':8s} | {o['Er_low']:6.1f}"
              + ("   (Gaussian: mean energy)" if g else ""))
        if not g and o["resolved"]: e.append((o["k"] - s["k"], o["sk"], o["E"] - s["Emax"], o["sE"], o["Er_low"] - s["Emax"], abs(o["k"] - s["k"]) < .5 and abs(o["E"] - s["Emax"]) < .03 * s["Emax"]))
    e, dec = np.array(e, float), np.array(dec); rms = lambda x: np.sqrt((x ** 2).mean())
    print(f"\nexchange read correctly: {sum(s['regime'] == o['regime'] for s, o in L)}/{len(L)}")
    print(f"edge resolved: {(~dec[:, 0] & dec[:, 1]).sum()}/{(~dec[:, 0]).sum()} systems with an edge, {(dec[:, 0] & dec[:, 1]).sum()}/{dec[:, 0].sum()} Gaussian ones")
    print(f"k:    mean error {e[:, 0].mean():+.2f}, rms {rms(e[:, 0]):.2f}, within 2 s.e. {(abs(e[:, 0]) < 2 * e[:, 1]).sum()}/{len(e)}")
    print(f"Emax: mean error {e[:, 2].mean():+.2f}, rms {rms(e[:, 2]):.2f} kJ/mol, within 2 s.e. {(abs(e[:, 2]) < 2 * e[:, 3]).sum()}/{len(e)}")
    print(f"Arrhenius at the lowest coverage, taken as Emax: mean error {e[:, 4].mean():+.2f}, rms {rms(e[:, 4]):.2f} kJ/mol")
    print(f"k within 0.5 and Emax within 3 %: {int(e[:, 5].sum())}/{(~dec[:, 0]).sum()} systems with an edge")
    return e

if __name__ == "__main__":
    with Pool() as p: table(p.map(one, range(64), 1))
