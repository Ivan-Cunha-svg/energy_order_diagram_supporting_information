"""Figure of zubkov2007.py: N2 on five films of porous amorphous ice. Reads zubkov2007_reading.json, zubkov2007_fits_constant_sticking.json
and zubkov2007_fits_interaction.json (python3 zubkov2007.py data | constant | interaction). Usage: python3 fig_zubkov2007.py   (writes fig_zubkov2007.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from zubkov2007 import *

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
D = json.load(open(HERE / "zubkov2007_reading.json")); F = json.load(open(HERE / "zubkov2007_fits_constant_sticking.json")); G = json.load(open(HERE / "zubkov2007_fits_interaction.json")); i, T, y, x = np.array(D["points"]); MK = "o^sDv"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.69, 2.85), gridspec_kw=dict(left=.068, right=.985, bottom=.155, top=.93, wspace=.36, width_ratios=(1.12, 1.12, .8)))

for th in (.05, .1, .2, .3):                                                            # (a) five temperatures at the same coverage
    u = np.array([(1e3 / np.interp(-np.log(th), -x[i == f], T[i == f]), np.interp(-np.log(th), -x[i == f], y[i == f])) for f in range(5)]); p = np.polyfit(*u.T, 1)
    X = np.array([u[:, 0].min() - .25, u[:, 0].max() + .25]); a.plot(X, np.polyval(p, X), "k", lw=.7, zorder=1)
    for f in range(5): a.plot(*u[f], MK[f], color="k", mfc="white", ms=4.4, mew=.9)
    a.text(X[1] + .1, np.polyval(p, X[1]), f"θ = {th:g}" if th == .3 else f"{th:g}", va="center")
for f in range(5): a.plot([], [], MK[f], color="k", mfc="white", ms=4.4, mew=.9, label=f"{FILMS[f]}")
a.legend(title="film (ML)", loc="lower right", ncols=2, columnspacing=.6, labelspacing=.2, handletextpad=.1, borderpad=0, borderaxespad=.2); a.set_xlim(20.2, 30.3); a.set_ylim(-4.9, 1.9); a.set_xticks((22, 24, 26, 28))
a.set_xlabel("1000/T (K$^{-1}$)"); a.set_ylabel("ln[r/(ML s$^{-1}$)]", labelpad=2)

X, Y, sx, sy = (np.array(D[k]) for k in ("RTs", "Er", "sd_RTs", "sd_Er")); RT0 = R * np.mean(D["T0"])                                                 # (b) the diagram
b.axvspan(0, RT0, color="0.93", lw=0, zorder=0); b.text(RT0 / 2, 9.0, "s < 1", ha="center", color="0.3")
for k, ls, col in ((1, "-", "#c4552d"), (2.6, "--", "#1f77a8")): u = np.array([0, X[-1]]); b.plot(u, Y[-1] + k * (X[-1] - u), ls, color=col, lw=1.2, zorder=2)
b.errorbar(X, Y, sy, sx, fmt="o", color="k", ms=4.4, lw=.8, zorder=4); b.text(X[0] + .07, Y[0] + .3, "0.025"); b.text(X[5] + .07, Y[5] - .75, "θ = 0.22")
b.text(.48, 14.6, "edge, k = 2.6", color="#1f77a8"); b.text(.40, 10.6, "edge, k = 1", color="#c4552d"); b.set_xlim(0, 2.05); b.set_ylim(8.6, 17.8); b.set_xlabel("RT s (kJ mol$^{-1}$)"); b.set_ylabel("E$_r$ (kJ mol$^{-1}$)", labelpad=2)

n = len(x); ks = np.array(sorted(float(k[5:]) for k in F["chi2"] if k.startswith("edge"))); chi = np.array([F["chi2"][f"edge {k:g}"] for k in ks])      # (c) how sharp an edge the films allow
c.plot(ks, chi / n, "ko-", ms=3.6, lw=1); c.plot(ks, [G["chi2"][f"edge {k:g}"] / n for k in ks], "ko--", mfc="white", ms=3.6, lw=.8); c.text(7.6, 2.1, "ω = 0"); c.text(.6, .68, "ω free"); c.axhline(F["chi2"]["exponential"] / n, color="#2f8f6b", ls="-.", lw=1.1); c.axhline(1, color="#6b6b6b", lw=.6, ls=":"); c.set_yscale("log"); c.set_xlabel("Exponent k of the edge"); c.set_ylabel("χ² per point", labelpad=1)
c.set_xticks((1, 4, 8, 12, 16)); c.set_ylim(.25, 25); c.set_yticks((.5, 1, 2, 5, 10, 20), ("0.5", "1", "2", "5", "10", "20")); c.minorticks_off(); c.text(1, F["chi2"]["exponential"] / n * .93, "exponential, ω = 0", color="#2f8f6b", va="top")
for q, l in zip((a, b, c), "abc"): q.text(-.02, 1.03, f"({l})", transform=q.transAxes, weight="bold", fontsize=9, ha="right")
fig.savefig(HERE / "fig_zubkov2007.png"); fig.savefig(HERE / "fig_zubkov2007.pdf")
