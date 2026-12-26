"""Figures 2 and 3 of the article, from the exact rates of rate_coverage_law.py (300 K, Emax = 100 and W = 40 kJ/mol).
Figure 2: energy-order diagram, k = 1, 2, 3, in the two limits, and with partial exchange for k = 2.
Figure 3: rate against coverage from three initial coverages, k = 2, in the two limits.
Usage: python3 fig_energy_order_diagram.py   (about 1 min; writes fig_energy_order_diagram.png/.pdf and fig_initial_coverage.png/.pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rate_coverage_law import *
from scipy.optimize import brentq

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "legend.fontsize": 8, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
EQ, ISO = "#1f77a8", "#c4552d"; RT = R * T0; N = np.array([.3, .2, .1, .05, .03, .01, .003]); MK = {1: "o", 2: "s", 3: "^"}
def point(q): return observables(*q, np.log(N))
def letter(ax, l, dx=-.13): ax.text(dx, 1.03, f"({l})", transform=ax.transAxes, fontsize=9, weight="bold")

def diagram(v):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.69, 3.45), sharey=True, gridspec_kw=dict(left=.08, right=.985, bottom=.135, top=.925, wspace=.07)); X = np.array([0, 14.])
    for ax in (a, b): ax.axvspan(0, RT, color="#e6e6e6", lw=0); ax.text(RT / 2, 73.3, "s < 1", ha="center", color="#555555"); ax.set_xlim(0, 13.2); ax.set_ylim(72, 109); ax.set_xlabel("RT s (kJ mol$^{-1}$)")
    for k in (1, 2, 3):
        for Da, col, top, fill in ((0, ISO, EMAX + k * RT, "white"), (1e6, EQ, EMAX, EQ)):
            a.plot(X, top - k * X, color=col, lw=.8, ls="-" if Da else "--"); s, Er = v[k, Da]; a.plot(RT * s, Er, MK[k], color=col, mfc=fill, ms=4.6, mew=1)
    a.plot(0, EMAX, "*", color="k", ms=9, clip_on=False, zorder=6);
    for k, x, y, g in ((1, 10.4, 90.85, -18), (2, 10.3, 81.9, -33), (3, 8.65, 77.8, -44)): a.text(x, y, f"k = {k}", rotation=g, ha="center", va="center", rotation_mode="anchor")
    a.plot([], [], "o--", color=ISO, mfc="white", ms=4.6, lw=.8, label="isolated sites"); a.plot([], [], "o-", color=EQ, ms=4.6, lw=.8, label="internal equilibrium"); a.legend(loc="upper right", borderaxespad=.1)
    a.set_ylabel("E$_r$ (kJ mol$^{-1}$)"); letter(a, "a"); letter(b, "b", -.045); k = 2
    b.plot(X, EMAX + k * RT - k * X, color=ISO, lw=.8, ls="--"); b.plot(X, EMAX - k * X, color=EQ, lw=.8)
    for Da, col, mk, fill, lab in ((0, ISO, "s", "white", "0"), (1, "#8a6d3b", "D", "white", "1"), (10, "#6b6b6b", "v", "white", "10"), (100, "k", "^", "white", "100"), (1e4, EQ, "s", EQ, "10$^4$")):
        s, Er = v[k, Da]; b.plot(RT * s, Er, mk, color=col, mfc=fill, ms=4.6, mew=1, label=lab)
    b.legend(title="k = 2, Da =", loc="upper right", borderaxespad=.1); fig.savefig("fig_energy_order_diagram.png"); fig.savefig("fig_energy_order_diagram.pdf")

def full(k=2):
    E, w = site_energies(k); return E, w
def curves(Da, n0, how):
    """n, r: layer filled at random (occupancy n0 on every site) or from the strongest site down (equilibrium at the coverage n0)."""
    E, w = full()
    if how == "random": n, r = desorption_curve(E, w, T0, 0); return n0 * n, n0 * r                       # isolated sites only
    mu = None if n0 == 1 else brentq(lambda m: w @ (1 / (1 + np.exp((m - E) / RT))) - n0, 20, 130); return desorption_curve(E, w, T0, Da, mu)

def doses():
    fig, axes = plt.subplots(1, 2, figsize=(6.69, 3.2), sharex=True, gridspec_kw=dict(left=.09, right=.985, bottom=.145, top=.915, wspace=.2)); D = (1., .4, .1); LW = (1.6, 1.3, 1.3)
    n1, r1 = curves(0, 1, "eq"); f1 = spline(n1, r1, 1e-4, .999)
    for ax, Da, col in zip(axes, (0, 1e4), (ISO, EQ)):
        for n0, ls, lw in zip(D, ("-", "--", ":"), LW):
            n, r = curves(Da, n0, "eq"); q = (n > 5e-4) & (n < n0 * .9995); ax.loglog(n[q], (1 + Da) * r[q], ls, color=col if n0 == 1 or Da else "#6c5b9e", lw=lw, zorder=3 if n0 == 1 else 4); ax.plot(n[q][0], (1 + Da) * r[q][0], "o", ms=4, color=col if n0 == 1 or Da else "#6c5b9e")
            if Da == 0 and n0 < 1: n, r = curves(0, n0, "random"); q = r > 0; n, r = n[q], r[q]; q = (n > 5e-4) & (n < n0 * .9995); ax.loglog(n[q], r[q], ls, color="k", lw=lw); ax.plot(n[q][0], r[q][0], "o", ms=4, color="k"); m = .3 * n0; print(f"n0 = {n0}: random filling, ln(r_n0/r_1) at n = 0.3 n0:", round(float(np.interp(-m, -n, np.log(r)) - f1(np.log(m))), 2))
        ax.set_xlabel("Coverage n"); ax.set_xlim(1e-3, 1.25)
    a, b = axes; a.set_ylabel("Rate r (s$^{-1}$)"); b.set_ylabel("Rate r × (1 + Da) (s$^{-1}$)"); a.set_ylim(1e-7, 1e3); b.set_ylim(1e-7, 1e3)
    a.set_title("Isolated sites", fontsize=9, color=ISO); b.set_title("Internal equilibrium", fontsize=9, color=EQ); letter(a, "a", -.2); letter(b, "b", -.2)
    a.text(.0013, 3e-1, "filled at random", color="k"); a.text(.0013, 6e-2, "filled from the strongest\nsite down", color="#6c5b9e", va="top", linespacing=1.1); a.text(.25, 2e-6, "full layer", color=ISO)
    b.text(.0013, 6e1, "initial coverage 1 (solid), 0.4 (dashed),\nand 0.1 (dotted)", va="top", linespacing=1.1); b.text(.02, 1e-6, "the three curves\ncoincide", color=EQ, linespacing=1.1)
    fig.savefig("fig_initial_coverage.png"); fig.savefig("fig_initial_coverage.pdf")

if __name__ == "__main__":
    Q = [(k, Da) for k in (1, 2, 3) for Da in (0, 1e6)] + [(2, Da) for Da in (1, 10, 100, 1e4)]
    with ProcessPoolExecutor(3) as p: V = dict(zip(Q, p.map(point, Q)))
    diagram(V); doses()
