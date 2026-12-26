"""What E_r averages, the local order read between doses, layers prepared out of equilibrium, discrete energies, pairs.

Edge of exponent k at Emax = 100 kJ/mol, W = 40 kJ/mol, nu = 1e13 /s, 300 K, nonactivated adsorption, unless stated.
1) Mean energies. Internal equilibrium: E_r is the mean energy of the sites weighted by y(1 - y) (exact for any distribution and n).
   Isolated sites: E_r = E_d + t cov_d(kappa, -E), with E_d the mean energy of the molecules that leave and cov_d the covariance
   over them. Compared with E_r from derivatives, with E_d and with the mean energy of the adsorbed molecules.
2) s read between initial coverages at the same time and temperature: random filling gives 1 exactly; filling from the strongest
   site down gives kappa(weakest occupied)/<kappa>, not below 1.
3) Partial exchange, layer prepared out of equilibrium. Along one desorption curve: smallest s, and the share of the layer that leaves
   before s passes 1. Between two initial coverages at the same time: smallest s. Preparations: equilibrium at 300 K, equilibrium at
   200 K, sites filled from the strongest down, sites filled at random.
4) Sites with two energies, 85 and 100 kJ/mol (10 % of the strong ones), and three; sites spread by a Gaussian of 1 kJ/mol.
5) Two atoms that leave as a molecule, internal equilibrium, r = nu exp(-2 mu/RT)(1 - n)^2, energies per atom:
   E_r + kRT [s + 2n/(1 - n)] = 2 Emax, and s >= 2.
Usage: python3 energies_and_orders.py > energies_and_orders_output.txt      (about a minute)
"""
import numpy as np
from scipy.integrate import solve_ivp

R = 8.314462618e-3; EMAX, W, NU, T0 = 100., 40., 1e13, 300.; RT = R * T0
u, w0 = np.polynomial.legendre.leggauss(600); X = ((u + 1) / 2) ** 2; WX = w0 * (u + 1)
N = np.array([.3, .1, .03, .01, .003])

def edge(k): f = WX * X ** (k - 1); return EMAX - W * X, f / f.sum()
def kap(E, T): return NU * np.exp(-E / (R * T))

def solve(g, target, lo, hi):
    """bisection for a function that falls with its argument"""
    lo, hi = np.full(len(target), lo), np.full(len(target), hi)
    for _ in range(200): m = (lo + hi) / 2; up = g(m) > target; lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return (lo + hi) / 2

def state(E, f, T, limit, n):
    """occupancies (one row for each n) and the time (isolated sites) or mu"""
    if limit == "isolated":
        q = solve(lambda q: np.exp(-np.outer(np.exp(q), kap(E, T))) @ f, n, -40., 60.); return np.exp(-np.outer(np.exp(q), kap(E, T))), np.exp(q)
    occ = lambda m: 1 / (1 + np.exp(np.clip((m[:, None] - E) / (R * T), -700, 700))); m = solve(lambda m: occ(m) @ f, n, E.min() - 80, E.max() + 80); return occ(m), m

def lnr(E, f, T, limit, n): y, _ = state(E, f, T, limit, n); return np.log((y * kap(E, T)) @ f)

def s_Er(E, f, limit, n, h=.01, d=1.):
    s = (lnr(E, f, T0, limit, n * np.exp(h)) - lnr(E, f, T0, limit, n * np.exp(-h))) / (2 * h)
    return s, -R * (lnr(E, f, T0 + d, limit, n) - lnr(E, f, T0 - d, limit, n)) / (1 / (T0 + d) - 1 / (T0 - d))

def part1():
    print("1) mean energies, kJ/mol, at n =", N)
    for k in (1, 2, 3):
        E, f = edge(k); K = kap(E, T0)
        for limit in ("equilibrium", "isolated"):
            y, t = state(E, f, T0, limit, N); s, Er = s_Er(E, f, limit, N); ads = (y * E) @ f / N; a = y * K * f; a /= a.sum(1)[:, None]; Ed = a @ E
            if limit == "equilibrium": g = y * (1 - y) * f; exact = (g @ E) / g.sum(1)
            else: exact = Ed + t * ((a @ K) * Ed - a @ (K * E))
            print(f"  k={k} {limit:11s} E_r {np.round(Er, 2)}  identity {np.round(exact, 2)}  leaving {np.round(Ed, 2)}  adsorbed {np.round(ads, 2)}")

def part2():
    print("2) s between initial coverages n0 and 0.95 n0, isolated sites, same time and temperature, when the larger dose has fallen to 0.95 and 0.8 of n0")
    for k in (1, 2, 3):
        E, f = edge(k); K = kap(E, T0); o = np.argsort(-E); c = np.cumsum(f[o])
        for n0 in (.5, .2):
            def first(q):                                                          # strongest first, the last site partly filled
                y = np.zeros(len(E)); y[o] = np.clip((q - (c - f[o])) / f[o], 0, 1); return y
            out = []
            for fill in (lambda q: np.full(len(E), q), first):
                t = np.exp(solve(lambda q: np.exp(-np.outer(np.exp(q), K)) @ (f * fill(n0)), n0 * np.array([.95, .8]), -40., 60.)); Y = np.exp(-np.outer(t, K))
                n, r = [Y @ (f * fill(q)) for q in (n0, .95 * n0)], [Y @ (f * K * fill(q)) for q in (n0, .95 * n0)]; out.append(np.log(r[0] / r[1]) / np.log(n[0] / n[1]))
            print(f"  k={k} n0={n0}: random {np.round(out[0], 4)}   strongest first {np.round(out[1], 2)}")

def partial(E, f, H, y0):
    """hops to any other site, H tried for each desorption: dy/dt = -k y [1 + H (1 - n)] + H <k y> (1 - y), r = <k y>. Eq. 23 with Da = H
    is the same system with the time and the rate multiplied and divided by 1 + H (1 - n). Returns t, n, r"""
    K = kap(E, T0)
    def F(t, y): return -K * y * (1 + H * (1 - f @ y)) + H * (f @ (K * y)) * (1 - y)
    def J(t, y): return np.diag(-K * (1 + H * (1 - f @ y)) - H * (f @ (K * y))) + H * np.outer(K * y, f) + H * np.outer(1 - y, f * K)
    te = np.r_[0, np.logspace(-13, 8, 2100)]; Y = solve_ivp(F, (0, te[-1]), y0, method="BDF", jac=J, t_eval=te, rtol=1e-9, atol=1e-15).y
    return te, f @ Y, f @ (K[:, None] * Y)

def part3():
    print("3) partial exchange by hops, k = 2. Along one curve from n0 = 0.1: smallest s after 0.1 % of the layer has left / share of the layer gone when s passes 1 / s at n = 0.5 n0")
    x, w = np.polynomial.legendre.leggauss(160); x = (x + 1) / 2; E = EMAX - W * x; f = w * x; o = np.argsort(-E); c = np.cumsum(f[o])
    def eq(T): return lambda q: state(E, f, T, "equilibrium", np.array([q]))[0][0]
    def first(q): y = np.zeros(len(E)); y[o] = np.clip((q - (c - f[o])) / f[o], 0, 1); return y
    ways = (("equilibrium at 300 K", eq(300.)), ("equilibrium at 200 K", eq(200.)), ("strongest first", first), ("random", lambda q: np.full(len(E), q)))
    for name, y0 in ways:
        for H in (0, 1, 10, 100, 1e4):
            t, n, r = partial(E, f, H, y0(.1)); m = n > 1e-3 * n[0]; l, q = np.log(n[m]), np.log(r[m])
            g = l[0] - np.r_[np.geomspace(1e-3, 1, 120), np.linspace(1.02, 4, 100)]; s = np.gradient(np.interp(-g, -l, q), g)
            below = np.where(s < .999)[0]; gone = 1 - np.exp(g[below[-1]] - l[0]) if len(below) else 0.
            print(f"  {name:21s} H={H:<6g} {s.min():8.2f} {gone:7.3f} {np.interp(-(l[0] + np.log(.5)), -g, s):7.2f}")
    print("   Between initial coverages n0 and 0.95 n0 at the same time: smallest s while more than 5 % of the larger dose is left, n0 = 0.05, 0.1, 0.3, 0.6")
    for name, y0 in ways[1:]:
        for H in (0, 1, 10, 100, 1e4):
            out = []
            for n0 in (.05, .1, .3, .6):
                (t, n1, r1), (_, n2, r2) = partial(E, f, H, y0(n0)), partial(E, f, H, y0(.95 * n0)); m = n1 > .05 * n0; t, n1, r1, n2, r2 = t[m], n1[m], r1[m], n2[m], r2[m]; d = np.log(n1 / n2); m = d > 1e-4; out.append((np.log(r1 / r2)[m] / d[m]).min())
            print(f"  {name:21s} H={H:<6g} {np.round(out, 3)}")

def part4():
    print("4) few energies: E_r, s and occupancy of the strongest kind at n =", M := np.array([.5, .3, .2, .15, .12, .1, .08, .05, .02, .005]))
    z = np.linspace(-4, 4, 41); g = np.exp(-z * z / 2); g /= g.sum(); E3, f3 = np.array([80., 90., 100.]), np.array([.80, .15, .05])
    for name, E, f in (("85 (90 %) and 100 (10 %)", np.array([85., 100.]), np.array([.9, .1])), ("80 (80 %), 90 (15 %), 100 (5 %)", E3, f3), ("the same, spread 1 kJ/mol", (E3[:, None] + z).ravel(), (f3[:, None] * g).ravel())):
        for limit in ("equilibrium", "isolated"):
            s, Er = s_Er(E, f, limit, M); y, _ = state(E, f, T0, limit, M); print(f"  {name:32s} {limit:11s} E_r {np.round(Er, 1)}\n{'':47s} s   {np.round(s, 2)}\n{'':47s} y   {np.round(y[:, E.argmax()], 2)}")

def part5():
    print("5) associative desorption in internal equilibrium: smallest s, and E_r + kRT [s + 2n/(1 - n)] - 2 Emax at n =", N)
    for k in (1, 2, 3):
        E, f = edge(k); q = lambda T, n: -2 * state(E, f, T, "equilibrium", n)[1] / (R * T) + 2 * np.log1p(-n)
        s = (q(T0, N * np.exp(.01)) - q(T0, N * np.exp(-.01))) / .02; Er = -R * (q(T0 + 1, N) - q(T0 - 1, N)) / (1 / (T0 + 1) - 1 / (T0 - 1))
        print(f"  k={k} s {np.round(s, 2)}  E_r {np.round(Er, 1)}  {np.round(Er + k * RT * (s + 2 * N / (1 - N)) - 2 * EMAX, 2)}")

if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=170)
    part1(); part2(); part3(); part4(); part5()
