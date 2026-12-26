"""Figure 1 of the article: which molecules leave first, with and without exchange between the sites.
Top: drawing of the two limits. Bottom: occupied sites and origin of the desorbing molecules, computed at 300 K and n = 0.1 for the edge
with k = 2, Emax = 100 and W = 40 kJ/mol of rate_coverage_law.py. Usage: python3 fig_two_limits.py   (writes fig_two_limits.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "legend.fontsize": 8, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
EQ, ISO = "#1f77a8", "#c4552d"; RT = 8.314462e-3 * 300; EM, W, K = 100., 40., 2
fig = plt.figure(figsize=(6.69, 4.5)); LEFT = (.075, .565); WIDTH = .42

# drawing: potential energy along the surface; the wells are the sites, zero is the molecule in the gas
DEPTH = np.array([62, 90, 74, 97, 68, 83.]); X = np.arange(6) + .5
def potential(x, saddle):
    v = np.full_like(x, saddle * 1.)
    for c, d in zip(X, DEPTH): q = abs(x - c) < .5; v[q] = saddle - (d + saddle) * np.cos(np.pi * (x[q] - c)) ** 2
    return v
def arrow(ax, p, q, col, rad=0., ls="-"): ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8, ls=ls, connectionstyle=f"arc3,rad={rad}"))
x = np.linspace(0, 6, 1201)
for i, (title, saddle, col) in enumerate((("Isolated sites", -2, ISO), ("Internal equilibrium", -52, EQ))):
    ax = fig.add_axes([LEFT[i], .575, WIDTH, .35]); ax.axis("off"); ax.set_xlim(-.02, 6.02); ax.set_ylim(-112, 46)
    ax.fill_between(x, potential(x, saddle), -112, color="#e3e3e3", lw=0); ax.plot(x, potential(x, saddle), color="#555555", lw=1); ax.plot([0, 6], [0, 0], color="#555555", lw=.6, ls=(0, (4, 3)))
    ax.text(6, 3, "gas", ha="right", va="bottom", color="#555555"); full = (1, 3, 5)
    for j in range(6):
        y = -DEPTH[j] + 10
        ax.plot(X[j], y, "o", ms=8, mfc=col if j in full else "none", mec=col if j in full else "#999999", mew=.9, ls="", alpha=1)
    if i == 0:
        arrow(ax, (X[5], -DEPTH[5] + 20), (X[5], 26), col); ax.text(X[5] - .12, 27, "next to leave: the weakest\nsite still occupied", ha="right", va="center", color=col, linespacing=1.1)
    else:
        for j, k in ((1, 0), (1, 2), (3, 2), (3, 4), (5, 4)): arrow(ax, (X[j], -DEPTH[j] + 21), (X[k] + (.1 if k < j else -.1), -DEPTH[k] + 20), "#555555", rad=.75 if k < j else -.75)
        for j in (0, 2, 4): arrow(ax, (X[j], -DEPTH[j] + 22), (X[j], 26), col, ls="-")
        ax.text(X[2] + .5, 30, "leave from any site, after migration", ha="center", va="bottom", color=col)
    ax.set_title(title, fontsize=9, color=col, pad=5); ax.text(-.075 if i else -.13, 1.03, f"({'ab'[i]})", transform=ax.transAxes, fontsize=9, weight="bold")

# occupied sites and origin of the molecules that leave
E = np.linspace(EM - W, EM, 4001); f = K * (EM - E) ** (K - 1) / W ** K; I = lambda g: np.trapezoid(g, E); n = .1
yiso = lambda z: np.exp(-np.exp((z - E) / RT)); yeq = lambda z: 1 / (1 + np.exp((z - E) / RT)); kap = np.exp(-(E - EM) / RT)
for i, (y, col) in enumerate(((yiso, ISO), (yeq, EQ))):
    z = brentq(lambda q: I(f * y(q)) - n, 40, 130); occ = f * y(z); flux = f * kap * y(z); flux /= I(flux); print(["isolated", "equilibrium"][i], "n", round(I(occ), 4), "mean energy of the adsorbed", round(I(E * occ) / n, 1), "and of the leaving", round(I(E * flux), 1), "kJ/mol")
    ax = fig.add_axes([LEFT[i], .1, WIDTH, .39]); ax.plot(E, 100 * f, color="#777777", lw=1); ax.fill_between(E, 100 * occ, color=col, alpha=.45, lw=0)
    ax.plot(E, 100 * flux, color="k", lw=1.4, ls="--"); ax.set_xlim(58, 101.5); ax.set_ylim(0, 17.5); ax.set_xlabel("Site energy E (kJ mol$^{-1}$)"); ax.set_yticks((0, 5, 10, 15))
    if i == 0:
        ax.set_ylabel("Density (% per kJ mol$^{-1}$)"); ax.text(64.5, 4.95, "all sites", color="#555555"); ax.text(93.4, 2.2, "occupied", color=col); ax.text(81.2, 9.5, "origin of the\nmolecules that leave", ha="right")
    else: ax.set_yticklabels([]); ax.text(93.4, 2.2, "occupied", color=col); ax.text(63.5, 6.0, "origin of the molecules that leave"); ax.text(60, 2.0, "all sites\n(gray line)", color="#555555", va="center", linespacing=1.1)
    ax.text(-.075 if i else -.13, 1.03, f"({'cd'[i]})", transform=ax.transAxes, fontsize=9, weight="bold")
if __name__ == "__main__": fig.savefig("fig_two_limits.png"); fig.savefig("fig_two_limits.pdf")
