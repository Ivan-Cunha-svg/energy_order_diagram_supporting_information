"""Linear law between the energy of desorption at fixed coverage and the local order, checked on exact integrals.

r = -dn/dt is the rate of desorption into vacuum. Observables:
    s   = dln r/dln n |_T              (local order)
    E_r = -R dln r/d(1/T) |_n          (activation energy at fixed coverage)
Edge f(E) ~ (Emax - E)^(k-1), E_d = E, common prefactor. Predicted:
    isolated sites (Da = 0):                  E_r + kRT s = Emax + kRT
    layer in internal equilibrium (Da >> 1):  E_r + kRT s = Emax
Exchange between sites enters through readsorption (Damkohler number Da, independent of T); surface
migration gives the same equilibrium limit.

Part 1: residual of the law against Da, k = 1, 2, 3.
Part 2: bound s >= 1 for independent sites, random distributions of site energies.
Part 3: mean-field attraction on a uniform surface, which takes s below 1.
Usage: python3 rate_coverage_law.py   (about 1 min; Figures 2 and 3 are made by fig_energy_order_diagram.py)
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

R = 8.314462e-3; NU = 1e13; EMAX, W = 100.0, 40.0; T0 = 300.0
NS = np.array([.3, .1, .03, .01, .003])

def site_energies(k, n=160):
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2
    return EMAX - W * x, w * k * x**(k - 1)

def desorption_curve(E, w, T, Da, mu=None):
    """n(t), r(t), from the full layer or from a layer in equilibrium at the potential -mu."""
    k0 = NU * np.exp(-E / (R * T))
    y0 = np.ones_like(E) if mu is None else 1 / (1 + np.exp((mu - E) / (R * T)))
    def f(t, y):
        a = k0 * y; x = Da * (w @ a) / (1 + Da * (w @ (1 - y))); return -a + x * (1 - y)
    def jac(t, y):
        S = w @ (k0 * y); D = 1 + Da * (w @ (1 - y)); x = Da * S / D
        return np.diag(-k0 - x) + np.outer(1 - y, Da * w * k0 / D + Da * S * Da * w / D**2)
    te = np.r_[0, np.logspace(-4, 9 + np.log10(1 + Da), 600)]
    y = solve_ivp(f, (0, te[-1]), y0, method="BDF", jac=jac, t_eval=te, rtol=1e-8, atol=1e-14).y
    return w @ y, (w @ (k0[:, None] * y)) / (1 + Da * (w @ (1 - y)))

def spline(n, r, lo=5e-5, hi=.98):
    m = (n > lo) & (n < hi); a, b = np.log(n[m])[::-1], np.log(r[m])[::-1]
    g = np.r_[True, np.diff(a) > 1e-9]; return CubicSpline(a[g], b[g])

def observables(k, Da, L, d=2.0):
    E, w = site_energies(k); S = [spline(*desorption_curve(E, w, T, Da)) for T in (T0 - d, T0, T0 + d)]
    return S[1](L, 1), -R * (S[2](L) - S[0](L)) / (1 / (T0 + d) - 1 / (T0 - d))

def part1():
    print("1) (E_r + kRT s - Emax), kJ/mol, at n =", NS)
    for k in (1, 2, 3):
        for Da in (0, 1, 1e2, 1e4, 1e6):
            s, Er = observables(k, Da, np.log(NS))
            print(f"  k={k} Da={Da:<8g} s={np.round(s,2)}  {np.round(Er+k*R*T0*s-EMAX,2)}  (kRT={k*R*T0:.2f})")

def part2(cases=300):
    """Bounds for independent sites with any distribution: s >= 1? is (s-1)/r non-increasing in r?"""
    g = np.random.default_rng(3); floor_ = {}; rises = {}
    for Da in (0, 1, 30, 1e3, 1e6):
        ms, up = 9., 0
        for _ in range(cases // 5):
            m = g.integers(1, 6); E = g.uniform(60, 100, m); w = g.dirichlet(np.ones(m))
            mu = None if g.random() < .5 else g.uniform(60, 95)
            n, r = desorption_curve(E, w, T0, Da, mu)
            q = spline(n, r, 1e-3 * n[0], n[0] * .999); L = np.linspace(q.x[2], q.x[-3], 200); s = q(L, 1)
            ms = min(ms, s.min()); z = np.log(np.maximum(s - 1, 1e-12)) - q(L); sel = s > 1.01
            if sel.sum() > 5: up += np.any(np.diff(z[sel]) > .02)
        print(f"  Da={Da:<8g} smallest s = {ms:.4f}   cases where (s-1)/r increases with r: {up}/{cases//5}")

def part3():
    print("3) mean-field attraction, uniform surface, omega = RT and 2RT: smallest s (without readsorption s = 1 - omega*theta/RT)")
    th = np.linspace(.01, .95, 400)
    for c in (1, 2):
        iso = np.log(th) - c * th; eq = iso - np.log(1 - th)
        for name, lr in (("vacuum, no readsorption", iso), ("layer in equilibrium, with readsorption", eq)):
            print(f"  omega={c}RT {name}: s min = {np.gradient(lr, np.log(th)).min():.2f}")

if __name__ == "__main__":
    part1(); print("2) independent sites, random distributions"); part2(); part3()
