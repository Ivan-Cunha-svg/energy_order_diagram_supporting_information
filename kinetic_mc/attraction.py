"""Attraction between nearest neighbours in a layer in internal equilibrium: smallest s, and shift of the line.

k = 2, 256 x 256 sites, 2 surfaces, T = 280, 300, 320 K; w = 0, 1 and 1.5 RT (300 K; the lattice of equal sites condenses above
1.763 RT). Energies laid at random or in patches of 16 x 16 equal sites; attraction acts between neighbours on the lattice.
Hops go to any site of the surface, which keeps detailed balance and therefore the equilibrium, and reaches it sooner than hops to
neighbours (H = 300, the same at the three T). First table: equal sites against the Bethe (quasi-chemical) approximation, and
what hops to neighbours give at the same H.
Writes the simulated curves (attraction_runs.npz), then attraction.npz and the tables.
python3 attraction.py read   reads the curves already there."""
import sys
from surfaces import *

k = 2; RT = R * T0; REPS = 2; WS = (0., 1., 1.5)
SURF = [(0., 1), (5 * RT, 1), (10 * RT, 1), (40., 1), (5 * RT, 16), (10 * RT, 16), (40., 16)]
GRID = np.log(np.geomspace(.025, .45, 30))

if __name__ == "__main__":
    H1 = 300
    jobs = [(k, W, p, H1, w * RT, T, r, 1) for W, p in SURF for w in WS for T in TS for r in range(REPS)]
    extra = [(k, 0., 1, 1000, w * RT, T0, r, 1) for w in WS[1:] for r in range(REPS)] + [(k, 0., 1, 300, w * RT, T0, r) for w in WS[1:] for r in range(REPS)]; jobs += extra
    if "read" not in sys.argv: res = simulate(jobs); np.savez_compressed("attraction_runs.npz", runs=np.array([res[j][:2] for j in jobs]))
    res = dict(zip(jobs, np.load("attraction_runs.npz")["runs"])); chk = {(w, j[6], j[3]): res[j] for j in extra for w in WS if abs(w * RT - j[4]) < 1e-9}
    n = np.array([.03, .1, .3]); ex = lambda v: np.interp(np.log(n), v[0], v[1] - v[0]) - np.log(1e13) + 100 / (R * T0)
    for w in WS[1:]:
        a = np.exp(w); pe = 2 * (1 - n) / (np.sqrt(1 + 4 * n * (1 - n) * (a - 1)) + 1)
        print("equal sites, w = %.1f RT, n = %s: ln(r/n k0) %s; H = 1000 %s; Bethe %s; hops to neighbours, H = 300 %s" % (w, n, *[np.round(q, 3) for q in (np.mean([ex(res[k, 0., 1, H1, w * RT, T0, r, 1]) for r in range(REPS)], 0),
              np.mean([ex(chk[w, r, 1000]) for r in range(REPS)], 0), 4 * np.log(pe + (1 - pe) / a), np.mean([ex(chk[w, r, 300]) for r in range(REPS)], 0))]))
    print("n =", NS, " H = %d" % H1); out = []
    for W, p in SURF:
        E = K.energies(k, L, p, np.random.default_rng(0), W=W) if W else np.full(L * L, 100.)
        for w in WS:
            C = [{T: res[k, W, p, H1, w * RT, T, r, 1][:2] for T in TS} for r in range(REPS)]
            q = np.array([observables(c, E) for c in C]); s = np.array([observables(c, E, GRID)[1] for c in C]); sm = s.mean(0); i = sm.argmin()
            rho = q[:, 2] + (k * RT * q[:, 1] if W else 0) - 100; m = lambda a: (a.mean(0), a.std(0, ddof=1) / len(a)**.5)
            print("W = %4.1f RT  %-7s w = %.1f RT  smallest s = %.2f +- %.2f at n = %.2f   s %s   E_r %s%s %s +- %s" % (W / RT, "random" if p == 1 else "16x16", w, sm[i], m(s)[1][i], np.exp(GRID[i]),
                  np.round(m(q[:, 1])[0], 2), "", "+ kRT s - Emax" if W else "- E", np.round(m(rho)[0], 1), np.round(m(rho)[1], 1)), flush=True)
            out.append((W / RT, p, w, sm, m(s)[1], *m(q[:, 2]), *m(rho)))
    np.savez("attraction.npz", surf=[o[:3] for o in out], n=np.exp(GRID), s=[o[3] for o in out], ds=[o[4] for o in out], Er=[o[5] for o in out], shift=[o[7] for o in out], dshift=[o[8] for o in out], NS=NS)
