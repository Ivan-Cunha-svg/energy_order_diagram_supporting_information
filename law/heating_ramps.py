"""The law of rate_coverage_law.py under linear heating: s and E_r at fixed (n, T), read from seven heating rates
(0.03 to 30 K/s). For isolated sites the law is approximate (equivalent temperature); for a layer in internal equilibrium
the rate is a function of state.
Usage: python3 heating_ramps.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from rate_coverage_law import site_energies, R, NU, EMAX

def ramp(k, Da, b, Ti=200.0, Tf=560.0):
    E, w = site_energies(k); kd = lambda t: NU * np.exp(-E / (R * (Ti + b * t)))
    def f(t, y):
        a = kd(t) * y; x = Da * (w @ a) / (1 + Da * (w @ (1 - y))); return -a + x * (1 - y)
    def jac(t, y):
        K = kd(t); S = w @ (K * y); D = 1 + Da * (w @ (1 - y)); x = Da * S / D
        return np.diag(-K - x) + np.outer(1 - y, Da * w * K / D + Da * S * Da * w / D**2)
    te = np.linspace(0, (Tf - Ti) / b, 3000)
    y = solve_ivp(f, (0, te[-1]), np.ones_like(E), method="BDF", jac=jac, t_eval=te, rtol=1e-8, atol=1e-14).y
    T = Ti + b * te; K = NU * np.exp(-E[:, None] / (R * T)); n = w @ y; r = (w @ (K * y)) / (1 + Da * (w @ (1 - y)))
    m = (n > 1e-4) & (n < .98); a = np.log(n[m])[::-1]; g = np.r_[True, np.diff(a) > 1e-9]
    return CubicSpline(a[g], T[m][::-1][g]), CubicSpline(a[g], np.log(r[m][::-1][g]))

if __name__ == "__main__":
    for k in (1, 2, 3):
        for Da in (0, 1e4):
            curves = [ramp(k, Da, b) for b in (.03, .1, .3, 1, 3, 10, 30)]
            def lr(l):
                x = np.array([1 / q[0](l) for q in curves]); y = np.array([q[1](l) for q in curves]); o = np.argsort(x)
                return CubicSpline(x[o], y[o])
            for n in (.3, .1, .03, .01):
                l = np.log(n); x0 = 1 / curves[3][0](l); Er = -R * lr(l)(x0, 1); s = (lr(l + .02)(x0) - lr(l - .02)(x0)) / .04
                print(f"k={k} Da={Da:<6g} n={n:<5g} T={1/x0:.0f} K  E_r={Er:.2f}  s={s:.2f}  E_r+kRT s-Emax={Er+k*R/x0*s-EMAX:.2f}  (kRT={k*R/x0:.2f})")
