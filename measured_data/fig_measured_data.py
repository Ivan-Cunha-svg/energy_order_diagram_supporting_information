"""Figure 4 of the article: n-alkanes on MgO(100) (Tait et al. 2005), on amorphous ice (Smith et al. 2016), and N2 on porous amorphous ice
(Zubkov et al. 2007). Reads tait2005_curves.json (written by tait2005_curves.py), zubkov2007_reading.json (zubkov2007.py data) and the data of
Smith et al. in data/. Usage: python3 fig_measured_data.py   (writes fig_measured_data.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import smith2016 as sm
import zubkov2007 as zb

HERE = Path(__file__).parent; J = json.loads((HERE / "tait2005_curves.json").read_text()); Z = json.loads((HERE / "zubkov2007_reading.json").read_text())
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "legend.frameon": False, "mathtext.default": "regular",
    "pdf.fonttype": 42, "savefig.dpi": 600})
G = ("CH4", "C2H6", "C3H8", "C4H10", "C6H14", "C8H18")
NAME = dict(CH4="CH$_4$", C2H6="C$_2$H$_6$", C3H8="C$_3$H$_8$", C4H10="C$_4$H$_{10}$", C6H14="C$_6$H$_{14}$", C8H18="C$_8$H$_{18}$")
COLOR = dict(zip(G, ("#0b3c5d", "#1f77a8", "#3a9d9d", "#b8860b", "#c4552d", "#7a1f3d"))); MK = dict(zip(G, "os^Dv<"))
fig, ax = plt.subplots(2, 2, figsize=(6.69, 6.1), gridspec_kw=dict(wspace=.27, hspace=.5, left=.082, right=.985, bottom=.065, top=.865))

a = ax[0, 0]; q = "0.3"; x = np.arange(6); d = [J[g]["dose"][q] for g in G]
a.axhline(0, color="0.35", lw=.9)
a.plot(x + .2, [v["dif_random"] for v in d], "D", mfc="white", mec="#b03a2e", ms=5, label="isolated sites, random filling")
a.plot(x + .2, [v["dif_strongest"] for v in d], "v", mfc="white", mec="#6c5b9e", ms=5.5, label="isolated sites, strongest first")
a.errorbar(x - .1, [v["dif"] for v in d], [2 * v["edif"] for v in d], fmt="o", color="k", ms=4.5, lw=1, capsize=2, label="measured (± 2 s.d.)", zorder=5)
a.set_xticks(x, [NAME[g] for g in G]); a.set_xlim(-.5, 5.5); a.set_ylim(-.75, 2.05)
a.set_ylabel("ln (r from low / r from high dose)", labelpad=2); a.set_title("MgO(100), n = 0.30 ML", loc="right", fontsize=8, pad=3)
a.legend(loc="lower left", bbox_to_anchor=(-.02, 1.09), handletextpad=.3, borderaxespad=0, labelspacing=.25)

b = ax[0, 1]
for i, g in enumerate(G):
    t = [float(k) for k, v in J[g]["E"].items() if .2 <= float(k) and np.isfinite(v[3]) and v[9] < 1.3]
    s = [J[g]["E"][str(k)][3] for k in t]; e = [J[g]["E"][str(k)][9] for k in t]; o = (i - 2.5) * .005
    b.errorbar(np.array(t) + o, s, e, fmt="-" + MK[g], color=COLOR[g], ms=3.8, lw=.9, elinewidth=.8, label=NAME[g])
c = ax[1, 0]; tpd, en = sm.read_data(); th = np.linspace(.08, .85, 60)
SPAN = dict(CH4=(3.06, 3.46), C2H6=(.71, .83), C3H8=(.53, .60))      # smith2016_output.txt
for g in G[:3]:
    c.plot(th, [sm.inversion(en[g], g, t)[0] for t in th], "--", color=COLOR[g], lw=1)
    Ts, lo, hi = sm.WINDOW[g]; v = sm.direct(g, tpd[g], Ts, lo, hi)[0]
    c.fill_between([lo, hi], *SPAN[g], color=COLOR[g], alpha=.25, lw=0); c.plot([lo, hi], [v, v], color=COLOR[g], lw=2)
c.text(.84, 3.75, NAME["CH4"], color=COLOR["CH4"], ha="right"); c.text(.88, 1.04, NAME["C2H6"], color=COLOR["C2H6"], ha="right", va="bottom"); c.text(.8, .45, NAME["C3H8"], color=COLOR["C3H8"], ha="right", va="top")
for p, xl in ((b, (.17, .63)), (c, (.05, .9))):
    p.set_yscale("log"); p.set_ylim(.17, 9); p.set_yticks([.2, .5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"]); p.minorticks_off(); p.set_xlim(*xl)
    p.axhspan(.17, 1, color="0.93", lw=0, zorder=0); p.axhline(1, color="0.35", lw=.9); p.set_xlabel("Coverage n (ML)"); p.set_ylabel("Local order s", labelpad=1)
b.text(.18, .19, "s < 1: not independent sites", color="0.3"); c.text(.065, .19, "s < 1: not independent sites", color="0.3")
b.legend(loc="lower left", bbox_to_anchor=(-.02, 1.09), ncols=3, columnspacing=.9, handletextpad=.3, handlelength=1.6, borderaxespad=0, labelspacing=.25)
b.set_title("MgO(100)", loc="right", fontsize=8, pad=3); c.set_title("Amorphous ice", loc="right", fontsize=8, pad=3)
c.plot([], [], color="0.3", lw=2, label="rates compared at the same T"); c.plot([], [], "--", color="0.3", lw=1, label="from the published E(n)")
c.legend(loc="lower left", bbox_to_anchor=(-.02, 1.09), handletextpad=.4, handlelength=1.6, borderaxespad=0, labelspacing=.25)

e = ax[1, 1]; zb.LANGMUIR = False                                    # N2: exact curves of a layer in equilibrium, constant sticking, at the temperatures of the films
H = np.geomspace(.02, .27, 30); t = np.interp(np.log(H), np.log(Z["theta"]), Z["T0"]); g = lambda kind, a, d: zb.ln_rate(kind, a, 13.8 * np.log(10), np.log(H) + d, t)
for kind, a01, ls, col, lab in (("exponential", (7.04, 1.10), "-.", "#2f8f6b", "exponential tail (fit)"), (("edge", 2.6), (7, 8), "--", "#1f77a8", "edge, k = 2.6"), (("edge", 1), (7, 6), "-", "#c4552d", "edge, k = 1")):
    e.plot(H, zb.R * t * (g(kind, a01, .15) - g(kind, a01, -.15)) / .3, ls, color=col, lw=1.3, zorder=2, label=lab)
e.errorbar(Z["theta"], Z["RTs"], Z["sd_RTs"], fmt="o", color="k", ms=4.4, lw=.8, zorder=4, label="measured"); e.legend(loc="lower right", borderaxespad=.1, labelspacing=.25, handlelength=2.2)
e.set_xscale("log"); e.set_xticks((.02, .05, .1, .2), ("0.02", "0.05", "0.1", "0.2")); e.minorticks_off(); e.set_xlim(.018, .3); e.set_ylim(0, 2.2); e.set_yticks((0, .5, 1, 1.5, 2))
e.set_xlabel("Coverage n (per site)"); e.set_ylabel("RT s (kJ mol$^{-1}$)"); e.set_title("N$_2$ on porous amorphous ice", loc="right", fontsize=8, pad=3)
for p, l in zip(ax.flat, "abcd"): p.text(-.15, 1.3 if l in "ab" else 1.2, f"({l})", transform=p.transAxes, fontsize=9, fontweight="bold")
if __name__ == "__main__": fig.savefig(HERE / "fig_measured_data.png"); fig.savefig(HERE / "fig_measured_data.pdf")
