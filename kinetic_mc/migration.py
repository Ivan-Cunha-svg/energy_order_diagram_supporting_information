"""Migration between sites without lateral interaction: from the line of isolated sites to that of internal equilibrium.

k = 2, Emax = 100, W = 40 kJ/mol, 256 x 256 sites, from the full layer (H >= 1000: from an equilibrium layer at n = 0.6), 280, 300 and 320 K, 4 surfaces for each case.
Surfaces: "mixed" (each hop to any site of the surface: the exact curve is known at every H), random (patches of 1 site), patches of
4 x 4 and 16 x 16 equal sites. H = hops tried per desorption event at 300 K. 
Writes the simulated curves (migration_runs.npz, about seven minutes on four cores), then migration.npz and the table.
python3 migration.py read   reads the curves already there."""
import sys
from surfaces import *

k, W = 2, 40.; RT = R * T0; REPS = 4
CASES = {0: (0, 1, 10, 100, 1000), 1: (1, 10, 100, 1000), 4: (10, 100, 1000, 10000), 16: (10, 100, 1000, 10000)}
NAME = {0: "mixed", 1: "random", 4: "patches 4x4", 16: "patches 16x16"}

if __name__ == "__main__":
    reps = lambda H: 2 if H == 10000 else REPS
    jobs = [(k, W, p, H, 0., T, r) for p, hs in CASES.items() for H in hs for T in TS for r in range(reps(H))]
    if "read" not in sys.argv: res = simulate(jobs); np.savez_compressed("migration_runs.npz", runs=np.array([res[j][:2] for j in jobs]))
    res = dict(zip(jobs, np.load("migration_runs.npz")["runs"]))
    out = []
    print("n =", NS, " kRT = %.2f kJ/mol\nphi = [ln r - ln r(isolated)] / [ln r(equilibrium) - ln r(isolated)]; residue = (E_r + kRT s - Emax)/kRT" % (k * RT))
    for p, hs in CASES.items():
        E = K.energies(k, L, max(p, 1), np.random.default_rng(0), W=W); iso, eq = F.isolated(E, T0, LN), F.equilibrium(E, T0, LN)
        for H in hs:
            q = np.array([observables({T: res[k, W, p, H, 0., T, r][:2] for T in TS}, E) for r in range(reps(H))])
            phi = 1 + q[:, 0] / (eq - iso); rho = (q[:, 2] + k * RT * q[:, 1] - 100) / (k * RT); m = lambda a: (a.mean(0), a.std(0, ddof=1) / len(a)**.5)
            line = "%-14s H=%-6g phi %s +- %s  s %s  residue %s +- %s" % (NAME[p], H, np.round(m(phi)[0], 3), np.round(m(phi)[1], 3), np.round(m(q[:, 1])[0], 2), np.round(m(rho)[0], 2), np.round(m(rho)[1], 2))
            if p == 0:
                dev = [np.mean((res[k, W, p, H, 0., T, r][1] - F.exchange(E, T, H * np.exp(depth(H) / R * (1 / T - 1 / T0)), res[k, W, p, H, 0., T, r][0]))[::4]) for T in TS for r in range(reps(H))]
                line += "  mean ln(r/exact) %.4f +- %.4f" % (np.mean(dev), np.std(dev, ddof=1) / len(dev)**.5)
            print(line, flush=True); out.append((p, H, *m(phi), *m(q[:, 1]), *m(q[:, 2]), *m(rho)))
    np.savez("migration.npz", cases=[(o[0], o[1]) for o in out], values=np.array([o[2:] for o in out]), NS=NS,
             curves=np.array([np.c_[res[k, W, p, H, 0., 300., 0][:2]] for p, hs in CASES.items() for H in hs]))
