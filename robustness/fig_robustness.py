"""Figure of the robustness tests. Reads prefactor.npz and tails.npz. Usage: python3 fig_robustness.py   (writes fig_robustness.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more, panels (a) to (d)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sites import *
import prefactor, tails

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
EQ, ISO = "#1f77a8", "#c4552d"; RT, k = R * T0, 2; n = np.geomspace(.003, .1, 6)
fig = plt.figure(figsize=(6.69, 6.6)); top = fig.add_gridspec(1, 3, left=.075, right=.99, top=.965, bottom=.64, wspace=.3); ax = [fig.add_subplot(top[i]) for i in range(3)]
d = fig.add_axes([.42, .07, .44, .465])

a = ax[0]; X = np.array([0, 12.])                                                      # (a) random prefactor
a.plot(X, k * RT - k * X, color=ISO, lw=1); a.plot(X, -k * X, color=EQ, lw=1)
for sd, mk in ((0., "o"), (1., "s"), (2., "^")):
    S = prefactor.make("random", sd)
    for lim, c in (("isolated", ISO), ("equilibrium", EQ)): s, E = s_Er(S, lim, n); a.plot(RT * s, E - EMAX, mk, color=c, mfc="white", ms=4.2, mew=.9)
    a.plot([], [], mk, color="k", mfc="white", ms=4.2, mew=.9, label=f"{sd:g}")
a.legend(title="s.d. of log$_{10}$ ν", loc="lower left", labelspacing=.2, handletextpad=.1, borderpad=0); a.text(7.4, -8, "isolated\nsites", color=ISO); a.text(.4, -14.5, "equilibrium", color=EQ)

b = ax[1]                                                                             # (b) ln nu linear in E, layer in equilibrium
for q, mk, ls in ((-.2, "v", ":"), (0., "o", "-"), (.2, "s", "--"), (.4, "D", "-.")):
    s, E = s_Er(prefactor.make("linear", q), "equilibrium", n); b.plot(X, -k / (1 - q) * X, ls, color=EQ, lw=.9); b.plot(RT * s, E - EMAX, mk, color=EQ, mfc="white", ms=4.2, mew=.9, label=f"{q:+.1f}".replace("-", "−") if q else "0")
b.legend(title="300 K/T$_i$", loc="lower left", labelspacing=.2, handletextpad=.1, borderpad=0)

c = ax[2]; m = np.geomspace(.003, .2, 40)                                              # (c) no power-law edge, layer in equilibrium
for i, ls, col, lab, xy in ((0, "-", "k", "edge, k = 2", (8.4, 79.6)), (3, "--", "#7a4a9c", "Gaussian", (2.05, 80.6)), (6, "-.", "#2f8f6b", "exponential", (5.25, 95.5)), (9, ":", "#b8860b", "edge + 1 %\nat 115", (7.1, 97))):
    E, w = tails.CASES[i][1](); s, Er = s_Er((E, np.full(len(E), LNU), w), "equilibrium", m); c.plot(RT * s, Er, ls, color=col, lw=1.3); c.text(*xy, lab, color=col if i != 9 else "#8a6508")
c.set_xlim(2, 12); c.set_ylim(78, 104); c.set_ylabel("E$_r$ (kJ mol$^{-1}$)", labelpad=1)
for q in ax[:2]: q.set_xlim(0, 12); q.set_ylim(-27, 5); q.set_ylabel("E$_r$ − E$_{max}$ (kJ mol$^{-1}$)", labelpad=1)
for q in ax: q.set_xlabel("RT s (kJ mol$^{-1}$)")

P, Q = np.load("prefactor.npz"), np.load("tails.npz")                                  # (d) readings
rows = [(Q, 0, "edge, k = 2, one prefactor"), (P, 1, "ν random, s.d. 0.5 decade"), (P, 2, "ν random, s.d. 1 decade"), (P, 5, "ln ν linear in E, 300 K/T$_i$ = +0.2"), (P, 6, "ln ν linear in E, 300 K/T$_i$ = +0.4"), (P, 8, "strongest 9 % of sites, ν × 100"),
        (Q, 5, "Gaussian cut at +2 s.d."), (Q, 7, "soft edge"), (Q, 8, "edge + 0.3 % of sites at 115"), (Q, 9, "edge + 1 % of sites at 115"), (Q, 3, "Gaussian, s.d. 8 kJ mol$^{-1}$"), (Q, 6, "exponential tail, 5 kJ mol$^{-1}$")]
y = np.arange(len(rows))[::-1]; d.axvline(0, color="#6b6b6b", lw=.7, zorder=0)
for j, (z, i, lab) in zip(y, rows):
    for l, (col, mk, up) in enumerate(((ISO, "o", .17), (EQ, "s", -.17))):
        q = z["q"][i, l]; ok = q[:, 1].sum(); d.errorbar(np.nanmean(q[:, 3]) - z["top"][i], j + up, xerr=np.nanstd(q[:, 3]), fmt=mk, color=col, mfc=col if ok > len(q) / 2 else "white", ms=4.5, lw=.8)
        d.text(1.05 if l == 0 else 1.2, j, f"{ok:.0f}", color=col, transform=d.get_yaxis_transform(), ha="center", va="center")
d.text(1.125, len(rows) - .35, f"accepted, of {len(q)}", transform=d.get_yaxis_transform(), ha="center", va="bottom")
d.set_yticks(y, [r[2] for r in rows]); d.set_ylim(-.6, len(rows) - .4); d.tick_params(axis="y", length=0); d.set_xlabel("E$_{max}$ read − energy exceeded by 0.1 % of the sites (kJ mol$^{-1}$)")
d.plot([], [], "o", color=ISO, label="isolated sites"); d.plot([], [], "s", color=EQ, label="equilibrium"); d.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), ncols=2, columnspacing=1, handletextpad=.1, borderpad=0)
for q, l, x in zip(ax, "abc", (-.2, -.2, -.2)): q.text(x, 1.03, f"({l})", transform=q.transAxes, fontsize=9, weight="bold")
fig.text(.012, .575, "(d)", fontsize=9, weight="bold")
if __name__ == "__main__": fig.savefig("fig_robustness.png"); fig.savefig("fig_robustness.pdf")
