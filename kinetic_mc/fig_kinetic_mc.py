"""Figure of the kinetic Monte Carlo. Reads migration.npz, exact_exchange.npz and attraction.npz.
Usage: python3 fig_kinetic_mc.py   (writes fig_kinetic_mc.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
EQ, ISO, MID = "#1f77a8", "#c4552d", "#6b6b6b"; RT = 8.314462618e-3 * 300; k = 2
z = np.load("migration.npz"); V = {tuple(c): v for c, v in zip(z["cases"], z["values"])}          # columns: phi, s, E_r, residue, each with its error
x = np.load("exact_exchange.npz"); A = np.load("attraction.npz")
fig, ax = plt.subplots(2, 2, figsize=(6.69, 6.0), gridspec_kw=dict(left=.085, right=.985, top=.955, bottom=.08, wspace=.27, hspace=.36))

a = ax[0, 0]; X = np.array([0, 13.])
a.plot(X, k * RT - k * X, color=ISO, lw=1); a.plot(X, -k * X, color=EQ, lw=1)
for key, col, mk, lab in (((0, 0), ISO, "o", "no migration"), ((1, 10), MID, "^", "random, H = 10"), ((1, 1000), EQ, "s", "random, H = 1000"), ((16, 10000), "k", "D", "patches 16 × 16, H = 10 000")):
    v = V[key]; a.errorbar(RT * v[2], v[4] - 100, v[5], fmt=mk, color=col, mfc="white", ms=4.5, lw=.8, label=lab)
a.set_xlim(0, 13); a.set_ylim(-26, 6); a.set_xlabel("RT s (kJ mol$^{-1}$)"); a.set_ylabel("E$_r$ − E$_{max}$ (kJ mol$^{-1}$)", labelpad=1); a.legend(loc="lower left", labelspacing=.3)
a.text(4.4, -1.6, "isolated sites", color=ISO, fontsize=8); a.text(.35, -7.6, "internal\nequilibrium", color=EQ, fontsize=8)

b, c = ax[0, 1], ax[1, 0]; j = 1                                                                  # n = 0.1
b.plot(x["H"], x["values"][:, 0, j], color="k", lw=.9, label="exact, hops to any site"); c.plot(x["H"], x["values"][:, 3, j], color="k", lw=.9, label="exact, hops to any site")
for p, col, mk, lab in ((0, "k", "o", "hops to any site"), (1, "#4a4a9c", "s", "random"), (4, "#2f8f6b", "^", "patches 4 × 4"), (16, "#b8860b", "D", "patches 16 × 16")):
    H = np.array(sorted(h for q, h in V if q == p and h > 0)); v = np.array([V[p, h] for h in H]); ls = "" if p == 0 else "--"
    b.errorbar(H, v[:, 0, j], v[:, 1, j], fmt=mk, ls=ls, color=col, mfc="white", ms=4.5, lw=.8, label=lab); c.errorbar(H, v[:, 6, j], v[:, 7, j], fmt=mk, ls=ls, color=col, mfc="white", ms=4.5, lw=.8, label=lab)
for q in (b, c): q.set_xscale("log"); q.set_xlim(.8, 1.3e5); q.set_xlabel("Hops tried per desorption event, H")
b.set_ylim(0, 1.03); b.set_ylabel("Approach to internal equilibrium, φ"); b.legend(loc="lower right", labelspacing=.3)
c.axhline(1, color=ISO, lw=1, zorder=0); c.axhline(0, color=EQ, lw=1, zorder=0); c.text(1.2e5, 1.03, "line of isolated sites", color=ISO, fontsize=8, ha="right"); c.text(1.2e5, .03, "line of internal equilibrium", color=EQ, fontsize=8, ha="right")
c.set_ylim(-.8, 1.15); c.set_ylabel("(E$_r$ + kRT s − E$_{max}$) / kRT", labelpad=1)

d = ax[1, 1]; d.axhline(1, color="0.35", lw=.8, ls=":")
S = A["surf"]; m, e = A["s"].min(1), np.array([q[i] for q, i in zip(A["ds"], A["s"].argmin(1))])
for w, col, dy in ((0., MID, 0), (1., "#7a5195", 0), (1.5, "#ef5675", 0)):
    for p, mk, ls, f in ((1, "o", "-", col), (16, "D", "--", "white")):
        g = (S[:, 2] == w) & ((S[:, 1] == p) | (S[:, 0] == 0)); o = np.argsort(S[g, 0])
        d.errorbar(S[g, 0][o], m[g][o], e[g][o], fmt=mk, ls=ls, color=col, mfc=f, ms=4.5, lw=.9, label=("random" if p == 1 else "patches 16 × 16") if w == 0 else None)
    d.text(17.0, m[(S[:, 2] == w) & (S[:, 1] == 1) & (S[:, 0] > 15)][0], "w = %g%s" % (w, " RT" if w else ""), color=col, fontsize=8, va="center")
d.set_xlim(-.6, 23); d.set_xticks([0, 5, 10, 15]); d.set_xlabel("Width of the distribution of energies, W / RT"); d.set_ylabel("Smallest s, 0.025 < n < 0.45", labelpad=1); d.legend(loc="lower right")
for q, l in zip(ax.flat, "abcd"): q.text(-.18, 1.03, f"({l})", transform=q.transAxes, fontsize=9, fontweight="bold")
if __name__ == "__main__": fig.savefig("fig_kinetic_mc.png"); fig.savefig("fig_kinetic_mc.pdf")
