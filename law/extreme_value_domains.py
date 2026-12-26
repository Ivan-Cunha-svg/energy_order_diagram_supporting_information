"""Tails of the three domains of attraction of extreme value theory in the energy-order diagram (E_r against RT s), at 300 K.

G(E) is the fraction of the sites above E, a = -G/G' its local scale and xi = da/dE (at the top of the spectrum) the tail index:
xi < 0 Weibull (an edge, k = -1/xi), xi = 0 Gumbel, xi > 0 Frechet. Barrier = E, nu = 1. All averages are exact sums over the sites.

  internal equilibrium, sticking that does not depend on n : s = n / <y(1-y)>,          E_r = mean of E weighted by f y(1-y)
  isolated sites from the full layer                       : s = <K^2>/<K>^2 (K = rate constant), E_r from the same averages

1) tails with a linear in E, a = xi (E - E0): distance from  E_r = E0 + RT s/xi  (equilibrium)  and  E_r = E0 + RT (s - 1)/xi  (isolated)
2) tails that are not of this form (Gaussian, stretched exponentials): RT s, E_r, the slope dE_r/d(RT s) between neighbouring
   coverages, and 1/a' at the energy exceeded by the fraction n of the sites
3) narrow exponential tails, decay energy e < RT: equilibrium does not see e, isolated sites do
4) the end of the Gaussian curve in equilibrium
Usage: python3 extreme_value_domains.py   (seconds)
"""
import numpy as np
from scipy.stats import norm

R = 8.314462618e-3; T0 = 300.; RT = R * T0; DE = .02


def grid(G, lo, hi):
    """energies and weights of narrow bins; what lies above hi goes to the last bin"""
    e = np.arange(lo, hi + DE, DE); g = G(e); return e[:-1] + DE / 2, np.append(g[:-2] - g[1:-1], g[-2])


def solve(target, amount, lo, hi):
    """parameter at which amount(p) = target; amount falls with p"""
    for _ in range(70):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if amount(mid) > target else (lo, mid)
    return (lo + hi) / 2


def equilibrium(E, f, n):
    """RT s and E_r at each n"""
    y = lambda mu: 1 / (1 + np.exp(np.clip((mu - E) / RT, -700, 700))); out = []
    for m in n:
        q = y(solve(m, lambda mu: f @ y(mu), E[0] - 60, E[-1] + 60)); g = f * q * (1 - q); out.append((RT * m / g.sum(), g @ E / g.sum()))
    return np.array(out).T


def isolated(E, f, n):
    y = lambda c: np.exp(-np.exp(np.clip((c - E) / RT, -700, 6))); out = []       # c: energy at which K t = 1
    for m in n:
        c = solve(m, lambda c: f @ y(c), E[0] - 60, E[-1] + 60); u = np.exp(np.clip((c - E) / RT, -700, 6)); g = f * y(c)   # u = K t
        A, B = g @ u, g @ u**2; E1 = g @ (u * E) / A; out.append((RT * m * B / A**2, E1 - (g @ (u**2 * E) - E1 * B) / A))
    return np.array(out).T


def edge(k, top, W): return lambda E: (np.clip(top - E, 0, W) / W)**k
def power(xi, E0, E1): return lambda E: (np.maximum(E - E0, E1 - E0) / (E1 - E0))**(-1 / xi)
def exponential(E1, e): return lambda E: np.minimum(1, np.exp(-(E - E1) / e))
def stretched(rho, E1, e): return lambda E: np.exp(-(np.clip(E - E1, 0, None) / e)**rho)
def gaussian(c, sd): return lambda E: norm.sf((E - c) / sd)

LIMITS = (("equilibrium", equilibrium), ("isolated", isolated))
SELF_SIMILAR = [("edge, k = 1", -1., 100., edge(1, 100, 40), 100.1), ("edge, k = 2", -.5, 100., edge(2, 100, 40), 100.1), ("edge, k = 3", -1 / 3, 100., edge(3, 100, 40), 100.1),
                ("power law, xi = 0.2", .2, 30., power(.2, 30, 50), 3000.), ("power law, xi = 0.4", .4, 30., power(.4, 30, 40), 9000.)]
OTHERS = [("Gaussian, s.d. 10", gaussian(60, 10), -10., 200.), ("stretched, rho = 2", stretched(2, 50, 20), 50., 200.), ("stretched, rho = 1/2", stretched(.5, 50, 1.), 50., 700.)]


def slope_ca(G, n, lo, hi):
    """1/a' at the energy where G = n"""
    out = []
    for m in n:
        c = solve(m, G, lo, hi); h = .05; a = lambda E: -2 * h * G(E) / (G(E + h) - G(E - h)); out.append(2 * h / (a(c + h) - a(c - h)))
    return np.array(out)


if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=150); n = np.array([.2, .1, .03, .01, 1e-3, 1e-4])
    print("1) self-similar tails, n =", n)
    for name, xi, E0, G, hi in SELF_SIMILAR:
        E, f = grid(G, 30., hi)
        for lim, fun in LIMITS:
            x, Er = fun(E, f, n); d = Er - (E0 + (x - (RT if lim == "isolated" else 0)) / xi); print(f"  {name:20s} {lim:11s} RT s {np.round(x, 2)}  E_r {np.round(Er, 1)}  E_r - line {np.round(d, 2)}")
    E, f = grid(exponential(50, 6), 50., 400.)
    for lim, fun in LIMITS: x, Er = fun(E, f, n); print(f"  {'exponential, e = 6':20s} {lim:11s} RT s {np.round(x, 2)}  E_r {np.round(Er, 1)}  expected RT s {6 + (RT if lim == 'isolated' else 0):.2f}")
    print("2) other tails: slope between n sqrt(2) and n / sqrt(2), and 1/a'; n =", n)
    for name, G, lo, hi in OTHERS:
        E, f = grid(G, lo, hi)
        for lim, fun in LIMITS:
            x, Er = fun(E, f, n); a, b = fun(E, f, n * 2**.5), fun(E, f, n / 2**.5); print(f"  {name:20s} {lim:11s} RT s {np.round(x, 2)}  E_r {np.round(Er, 1)}  slope {np.round((b[1] - a[1]) / (b[0] - a[0]), 1)}")
        print(f"  {'':20s} 1/a' {np.round(slope_ca(G, n, lo, hi), 1)}")
    print(f"3) exponential tails, n = 0.01 and 0.001: RT s (RT = {RT:.2f})")
    for e in (.5, 1., 2., 3., 4., 6.):
        E, f = grid(exponential(50, e), 50., 400.); print(f"  e = {e:<4g}" + "   ".join(f"{lim} {np.round(fun(E, f, [.01, .001])[0], 2)}" for lim, fun in LIMITS) + f"   e + RT = {e + RT:.2f}")
    print("4) Gaussian, s.d. 5 kJ/mol about 60, equilibrium: end point s = 1, E_r = 60 + sd^2/RT, slope -2 (sd/RT)^2")
    E, f = grid(gaussian(60, 5), 10., 160.); q = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]); x, Er = equilibrium(E, f, q); a, b = equilibrium(E, f, q * 1.2), equilibrium(E, f, q / 1.2)
    print(f"  n {q}\n  s {np.round(x / RT, 4)}\n  E_r {np.round(Er, 3)}  limit {60 + 25 / RT:.3f}\n  slope {np.round((b[1] - a[1]) / (b[0] - a[0]), 2)}  limit {-2 * (5 / RT)**2:.2f}")
