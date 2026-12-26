"""Deterministic curves with which the Monte Carlo is compared: sites without lateral interaction, any list of energies.

isolated(E, T)      each site empties by itself: n = <exp(-k t)>
equilibrium(E, T)   internal equilibrium: r = nu exp(-mu/RT) (1 - n)
exchange(E, T, H)   finite migration, each hop to a site drawn from the whole surface (no memory of the place):
                    dy_i/dt = -k_i y_i [1 + H (1 - n)] + H (1 - y_i) S,  S = <k y> = r.
Divided by 1 + H (1 - n), this is the equation of readsorption from a mixed gas of ../law/rate_coverage_law.py with Da = H:
the layer goes through the same states, and the rate is that rate times 1 + H (1 - n).
All return ln r at the values of ln n asked for.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

R = 8.314462618e-3; NU = 1e13


def groups(E, m=220):
    """list of energies -> at most m groups with weights: singles at the strong end, quantile groups after"""
    e, c = np.unique(np.round(E, 10), return_counts=True); e = e[::-1]; c = c[::-1] / len(E)
    if len(e) <= m: return e, c
    cut = np.unique(np.round(np.geomspace(1, len(e) + 1, 4 * m)).astype(int) - 1); step = max(1, len(cut) // m); cut = np.unique(np.r_[cut[::step], len(e)])
    w = np.add.reduceat(c, cut[:-1]); return np.add.reduceat(c * e, cut[:-1]) / w, w


def isolated(E, T, l, nu=NU):
    e, w = groups(E, 4000); k = nu * np.exp(-e / (R * T)); t = np.geomspace(1e-3 / k.max(), 60 / k.min(), 3000)
    Y = np.exp(-np.outer(t, k)); n = Y @ w; g = n > np.exp(np.min(l)) / 3
    return CubicSpline(np.log(n[g])[::-1], np.log((Y * k) @ w)[g][::-1])(l)


def equilibrium(E, T, l, nu=NU):
    e, w = groups(E, 1200); mu = np.linspace(e.min() - 12 * R * T, e.max() + 12 * R * T, 3000)
    n = (w / (1 + np.exp((mu[:, None] - e) / (R * T)))).sum(1)
    return np.log(nu) - np.interp(l, np.log(n[::-1]), mu[::-1]) / (R * T) + np.log1p(-np.exp(l))


def exchange(E, T, H, l, nu=NU, m=160):
    if H == 0: return isolated(E, T, l, nu)
    e, w = groups(E, m); k = nu * np.exp(-e / (R * T)); ks = k.min(); k = k / ks
    def f(t, y):
        S = w @ (k * y); g = 1 + H * (w @ (1 - y)); return -k * y + H * (1 - y) * S / g
    def jac(t, y):
        S = w @ (k * y); g = 1 + H * (w @ (1 - y)); return np.diag(-k - H * S / g) + H * np.outer(1 - y, w * k / g + S * H * w / g**2)
    s = solve_ivp(f, (0, 60 * (1 + H)), np.ones(len(e)), method="BDF", jac=jac, t_eval=np.r_[0, np.geomspace(1e-9, 60 * (1 + H), 1500)], rtol=1e-8, atol=1e-13)
    n = w @ s.y; r = w @ (k[:, None] * s.y); g = (n > np.exp(np.min(l)) / 3) & (n < .999)
    return CubicSpline(np.log(n[g])[::-1], np.log(r[g])[::-1])(l) + np.log(ks)
