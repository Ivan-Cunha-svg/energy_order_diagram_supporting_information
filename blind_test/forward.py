"""Exact desorption curves under linear heating for the blind test, and the errors of the instrument.

Site energies: E = Emax - W x, density of x proportional to x^(k-1) (1-x)^(b-1), so that the edge is a power law of exponent k
only near x = 0 (b = 1: up to the far end). Gaussian distributions (no edge) serve as decoys.
isolated    : each site empties by itself, dy/dT = -(nu/beta) exp(-E/RT) y; the integral over T is done for each energy.
equilibrium : the layer is always in internal equilibrium, r = nu exp(-mu/RT) (1 - n), with n(mu, T) from the same energies.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline

R = 8.314462618e-3
BETAS = (0.1, 0.3, 1.0, 3.0, 10.0)          # K/s, from the full layer
DOSES = (0.6, 0.3, 0.1)                     # initial coverages at 1 K/s, sites filled at random (or layer in equilibrium)
DT = 0.5                                    # K between readings
# errors of the instrument, one standard deviation ("typical"; the analysis is told these numbers)
SPEC = dict(white=2e-3, zero=1e-3,          # noise of each reading; constant and linear error of the rate zero (fractions of the peak)
            tcurve=0.2, tgain=3e-3, tlag=0.05,   # K for each curve; common relative error of T; common K per (K/s)
            scale=0.02)                     # sensitivity, for each curve


def energies(s, n=500):
    if s["kind"] == "gauss":
        z = np.linspace(-4, 5.5, n); w = np.exp(-z * z / 2); return s["Emax"] + s["W"] * z, w / w.sum()
    u, w = np.polynomial.legendre.leggauss(n); u = (u + 1) / 2; x = u * u
    w = w * u * x ** (s["k"] - 1) * (1 - x) ** (s["b"] - 1); return s["Emax"] - s["W"] * x, w / w.sum()


def window(s, E, beta, nend=2e-5):
    """T from where the weakest sites start to empty to where nothing is left"""
    t = lambda e, q: e / R / (np.log(s["nu"] * 300 / beta) - np.log(e / R / 300) + q)
    return max(t(E.min(), 6.0), 20.0), 1.12 * t(E.max(), 0.0)


class State:
    """ln r(ln n, T) of the layer in internal equilibrium"""
    def __init__(self, s, T0, T1, nT=70, nl=260):
        E, w = energies(s); T = np.linspace(T0, T1, nT); self.l = np.linspace(np.log(1e-6), np.log(.9995), nl); M = np.empty((nT, nl))
        for i, t in enumerate(T):
            mu = np.linspace(E.min() - 14 * R * t, E.max() + 16 * R * t, 500)
            n = (w / (1 + np.exp((mu[:, None] - E) / (R * t)))).sum(1)
            M[i] = np.interp(self.l, np.log(n[::-1]), mu[::-1]) / (R * t)
        self.f = RectBivariateSpline(T, self.l, M); self.lnu = np.log(s["nu"])
    def lnr(self, l, T): return self.lnu - self.f.ev(T, l) + np.log1p(-np.exp(l))


def curve(s, beta, dose=1.0, state=None):
    """T, r = -dn/dt (per second) and n at the readings, one every DT"""
    E, w = energies(s); a, b = window(s, E, beta); T = np.arange(a, b, DT)
    if s["regime"] == "isolated":
        q = 4; tf = np.arange(a, b, DT / q); K = s["nu"] * np.exp(-E / (R * tf[:, None])); d = DT / q / beta
        I = np.vstack([np.zeros(len(E)), np.cumsum((K[1:] + K[:-1]) / 2 * d, 0)]); y = dose * np.exp(-I)
        return tf[::q][:len(T)], ((K * y) @ w)[::q][:len(T)], (y @ w)[::q][:len(T)]
    f = lambda t, l: -np.exp(np.minimum(state.lnr(l, t) - l, 60)) / beta
    ev = lambda t, l: l[0] - np.log(1.2e-6); ev.terminal = True
    o = solve_ivp(f, (a, b), [np.log(min(dose, .999))], method="LSODA", rtol=1e-8, atol=1e-9, dense_output=True, events=ev, max_step=5)
    l = np.where(T <= o.t[-1], o.sol(np.minimum(T, o.t[-1]))[0], -40.); r = np.where(l > -39, np.exp(state.lnr(np.maximum(l, -13.8), T)), 0)
    return T, r, np.exp(l)


def exact(s, betas=BETAS, doses=DOSES):
    st = None
    if s["regime"] == "equilibrium":
        E, _ = energies(s); st = State(s, .97 * window(s, E, min(betas))[0], 1.03 * window(s, E, max(betas))[1])
    return [(b, 1.0, *curve(s, b, 1.0, st)[:2]) for b in betas] + [(1.0, d, *curve(s, 1.0, d, st)[:2]) for d in doses]


def instrument(curves, rng, spec=SPEC):
    """the readings: T and r with errors; beta and the order of the curves are known, the initial coverage is not"""
    g, lag, out = rng.normal(0, spec["tgain"]), rng.normal(0, spec["tlag"]), []
    for b, d, T, r in curves:
        pk = r.max(); x = np.linspace(-1, 1, len(T))
        out.append((b, T * (1 + g) + lag * b + rng.normal(0, spec["tcurve"]),
                    r * (1 + rng.normal(0, spec["scale"])) + pk * (rng.normal(0, spec["white"], len(T)) + rng.normal(0, spec["zero"]) + rng.normal(0, spec["zero"]) * x)))
    return out


def draw(rng, kind="edge"):
    """a system: hidden values drawn at random"""
    s = dict(kind=kind, regime=str(rng.choice(["isolated", "equilibrium"])), k=float(rng.uniform(1, 3)), b=float(rng.uniform(1, 3)),
             Emax=float(rng.uniform(60, 150)), nu=float(10 ** rng.uniform(13, 16)))
    s["W"] = s["Emax"] * float(rng.uniform(.3, .6))
    if kind == "gauss": s["Emax"], s["W"] = .75 * s["Emax"], .75 * s["Emax"] * float(rng.uniform(.08, .16)); s.update(k=None, b=None)
    return s
