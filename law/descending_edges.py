"""Heating at 1 K/s from three initial coverages: what the coincidence of the descending edges decides.
Filling "equilibrium" (deepest sites first, at 200 K) or "random" (same occupation on every site); isolated sites (Da = 0)
or layer in internal equilibrium (Da = 1e4). Prints r(T)/r_full(T) at the temperatures where the curve that starts from the
full layer has fallen to n = 0.3 and 0.1 of the n0 of the curve compared.
Usage: python3 descending_edges.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from rate_coverage_law import site_energies, R, NU
E, w = site_energies(2); T = np.linspace(200, 560, 3000)
def run(y0, Da):
    kd = lambda t: NU * np.exp(-E / (R * t))
    def f(t, y): a = kd(t) * y; return -a + Da * (w @ a) / (1 + Da * (w @ (1 - y))) * (1 - y)
    y = solve_ivp(f, (200, 560), y0, method="BDF", t_eval=T, rtol=1e-7, atol=1e-12).y
    return w @ y, (w @ (NU * np.exp(-E[:, None] / (R * T)) * y)) / (1 + Da * (w @ (1 - y)))
for Da in (0, 1e4):
    n1, r1 = run(np.ones_like(E), Da)
    for filling in ("equilibrium", "random"):
        for n0 in (.5, .25, .1):
            y0 = np.full_like(E, n0)
            if filling == "equilibrium":
                g = lambda m: 1 / (1 + np.exp((m - E) / (R * 200))); y0 = g(brentq(lambda m: w @ g(m) - n0, 0, 200))
            n, r = run(y0, Da); i = [np.argmin(abs(n1 - q * n0)) for q in (.3, .1)]
            print(f"Da={Da:<6g} filling {filling:<11s} n0={n0:<5g} r/r_full at the same T: {r[i[0]]/r1[i[0]]:.3f} {r[i[1]]/r1[i[1]]:.3f}")
