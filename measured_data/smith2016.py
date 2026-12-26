"""Local order of desorption in the data of Smith, May and Kay, J. Phys. Chem. B 120, 1979 (2016).

Two routes to s = dln r/dln theta |_T, up to 1 ML on amorphous ice:
  direct    : TPD curves of six doses (0.1 to 1.0 ML; their Fig. 7) compared at the same T;
  inversion : published E(theta) (their Fig. 11, constant prefactor), s = 1 - (dE/dln theta)/RT.
On graphene the authors themselves report zero order for the nine gases.
The data in data/ were digitized from the images of the article (scale from the ticks of the axes). The area of each curve
gives the nominal dose within 0.07 ML. The rate zero of ethane and propane was adjusted by less than 1 pixel for that.
Usage: python3 smith2016.py   (seconds)
"""
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid

R = 8.314462e-3; HERE = Path(__file__).parent
DOSE = np.array([1.0, .8, .6, .4, .2, .1])
NU = dict(Ar=6.2e11, Kr=1.2e14, Xe=4.6e14, N2=4.1e15, O2=5.4e14, CO=3.5e16, CH4=9.8e14, C2H6=9.5e15, C3H8=1.1e16)
PIXEL = dict(CH4=1 / 472, C2H6=1 / 453, C3H8=.6 / 487)        # ML/s per pixel

def read_data():
    t, e = {}, {}
    for l in csv.DictReader(open(HERE / "data/smith2016_fig7_rates_ice.csv")):
        v = list(l.values()); t.setdefault(v[0], []).append([float(x) for x in v[1:]])
    for l in csv.DictReader(open(HERE / "data/smith2016_fig11_E_theta_ice.csv")):
        e.setdefault(l["gas"], []).append((float(l["theta_ML"]), float(l["E_kJmol"])))
    return {k: np.array(v) for k, v in t.items()}, {k: np.array(v) for k, v in e.items()}

def isotherm(d, T0, h=.25):
    """theta and r of the six doses at T0. Heating rate 1 K/s, hence dtheta = -r dT."""
    T, M = d[:, 0], d[:, 1:]
    th = DOSE - cumulative_trapezoid(M, T, axis=0, initial=0)
    m = abs(T - T0) <= h
    v = lambda A: np.array([np.polyfit(T[m] - T0, A[m, j], 1)[1] for j in range(6)])
    return v(th), v(M)

def direct(gas, d, Ts, lo, hi):
    """regression ln r = a + s ln theta - (E/R)(1/T - 1/Tm) in a window of coverage."""
    X, y, Tm = [], [], np.mean(Ts)
    for T in Ts:
        for t, r in zip(*isotherm(d, T)):
            if lo < t < hi and r > .006: X.append([1, np.log(t), -(1 / T - 1 / Tm) / R]); y.append(np.log(r))
    X, y = np.array(X), np.array(y); c = np.linalg.lstsq(X, y, rcond=None)[0]
    return c[1], c[2], len(y), np.sqrt(np.mean((y - X @ c) ** 2))

def inversion(e, gas, th):
    """s at th, at the temperature where the curve passes through th with r = 0.1 ML/s."""
    m = e[:, 0] > .02; g = np.polynomial.Polynomial.fit(np.log(e[m, 0]), e[m, 1], 5)
    E = np.interp(th, e[:, 0], e[:, 1]); T = E / (R * np.log(NU[gas] * th / .1))
    return 1 - g.deriv()(np.log(th)) / (R * T), E, T

WINDOW = dict(CH4=(np.arange(36, 41, .5), .35, .85), C2H6=(np.arange(62, 67, .5), .3, .85), C3H8=(np.arange(78, 84, .5), .2, .75))

def main():
    tpd, en = read_data()
    print("area under each curve (ML), nominal doses", DOSE)
    for g, d in tpd.items(): print(f"  {g:5s}", np.round(np.trapezoid(d[:, 1:], d[:, 0], axis=0), 3))
    print("\ngas     window      s direct (range)       E_r direct   s inversion  published E")
    for g, (Ts, lo, hi) in WINDOW.items():
        s, E, n, res = direct(g, tpd[g], Ts, lo, hi); span = []
        for dz in (-.7, .7):                                         # rate zero
            q = tpd[g].copy(); q[:, 1:] += dz * PIXEL[g]; span.append(direct(g, q, Ts, lo, hi)[0])
        for half in (0, 1):                                          # halves of the window of T
            span.append(direct(g, tpd[g], np.array_split(Ts, 2)[half], lo, hi)[0])
        tm = np.sqrt(lo * hi); si, Ei, _ = inversion(en[g], g, tm)
        print(f"{g:5s} {lo:.2f}-{hi:.2f}  {s:5.2f} ({min(span):.2f} to {max(span):.2f})  n={n:2d} rms={res:.3f}  {E:6.1f}  {si:8.2f} {Ei:10.1f}")
    print("\ns from the published inversion\ngas     " + "".join(f"  th={t:<4}" for t in (.1, .2, .3, .5, .7)))
    for g in NU: print(f"{g:6s}", "".join(f"{inversion(en[g], g, t)[0]:9.2f}" for t in (.1, .2, .3, .5, .7)))

if __name__ == "__main__":
    main()
