"""Partial exchange between the sites: what the protocol of the blind test answers when the layer is in neither limit.

Rates under heating (k = 2, Emax = 100, W = 40 kJ/mol, nu = 1e13 /s), with the heating rates, the initial coverages and
the errors of the blind test. Exchange with all the other sites: by readsorption (Eq. 23), Da constant, or by hops over a saddle that
lies D below the gas, H = 4 exp(D/RT) tried for each desorption, which falls on heating. 12 draws of the errors.
Printed: exchange read as (equilibrium/undecided/isolated), edge accepted, k and Emax read. Where the answer is undecided no line is fitted;
the last two columns give what each of the two forms of the line would read then.
Usage: python3 partial_exchange.py > partial_exchange_output.txt      (a few minutes)
"""
import warnings
from multiprocessing import Pool
from sites import *

warnings.filterwarnings("ignore")
x, g = np.polynomial.legendre.leggauss(160); x = (x + 1) / 2; E = EMAX - W * x; f = g * x; NU = 1e13

def ramp(job):
    """dy/dt = -k y [1 + h (1 - n)] + h <k y> (1 - y), r = <k y> for hops to any site; with readsorption both are divided by 1 + Da (1 - n)"""
    kind, a, b, dose = job; lo, z = F.window(dict(nu=NU), E, b); T = np.arange(lo, z * (1.25 if kind == "gas" and a > 0 else 1.), F.DT)
    h = (lambda t: a) if kind == "gas" else (lambda t: 4 * np.exp(a / (R * t)))
    def rhs(t, y): K = NU * np.exp(-E / (R * t)); S = f @ (K * y); D = 1 + h(t) * (1 - f @ y); return (-K * y * D + h(t) * S * (1 - y)) / (b * (D if kind == "gas" else 1))
    Y = solve_ivp(rhs, (T[0], T[-1]), np.full(len(E), dose), method="LSODA", t_eval=T, rtol=1e-8, atol=1e-13).y
    n = f @ Y; r = f @ (NU * np.exp(-E[:, None] / (R * T)) * Y); r = r / (1 + a * (1 - n)) if kind == "gas" else r; r = np.where(n > 1e-9, r, 0.)
    top = np.where(n < 1e-6)[0]; m = min(len(T), top[0] + 25) if len(top) else len(T); return b, dose, T[:m], r[:m]

def read(a):
    C, i = a; rng = np.random.default_rng([7, i]); Q = F.instrument(C, rng); full, low = P.prepare(Q, F.SPEC); reg, de, di = P.exchange(full, low, F.SPEC)
    A = {l: P.collapse(P.points(full), l, F.SPEC) for l in ("equilibrium", "isolated")}; o = P.analyse(Q, F.SPEC, nboot=15, rng=rng)
    ok = bool(o.get("resolved", False)) and o["E"] > o["Er_low"] - R * T0
    return [("equilibrium", "undecided", "isolated").index(reg), ok, o.get("k", np.nan), o.get("E", np.nan), A["equilibrium"]["k"], A["equilibrium"]["E"], A["isolated"]["k"], A["isolated"]["E"]]

if __name__ == "__main__":
    CASES = [("gas", d) for d in (0, 1, 10, 30, 100, 1e3, 1e4)] + [("hops", d) for d in (0., 4., 8., 12., 16., 20.)]; jobs = [(*c, b, 1.) for c in CASES for b in F.BETAS] + [(*c, 1., d) for c in CASES for d in F.DOSES]
    with Pool(4) as p:
        S = p.map(ramp, jobs, 1); C = {c: [s for j, s in zip(jobs, S) if j[:2] == c] for c in CASES}
        Z = p.map(read, [(C[c], i) for c in CASES for i in range(12)], 1)
    Z = np.array(Z, float).reshape(len(CASES), 12, -1); m = lambda v: f"{np.nanmean(v):6.2f} ({np.nanstd(v):.2f})" if np.isfinite(v).any() else "      -      "
    print("exchange             eq/und/iso  accepted   k              Emax            read as equilibrium: k, Emax          read as isolated: k, Emax")
    for c, q in zip(CASES, Z):
        name = f"gas, Da = {c[1]:g}" if c[0] == "gas" else f"hops, D = {c[1]:g}, H = {4 * np.exp(c[1] / (R * 300)):.0f} at 300 K"
        print(f"{name:32s} {(q[:, 0] == 0).sum():2d}/{(q[:, 0] == 1).sum()}/{(q[:, 0] == 2).sum()}  {int(q[:, 1].sum()):2d}  " + "  ".join(m(q[:, j]) for j in range(2, 8)))
