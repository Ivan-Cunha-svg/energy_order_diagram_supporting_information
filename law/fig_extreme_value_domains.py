"""Figure of the three domains of extreme value theory in the energy-order diagram. Usage: python3 fig_extreme_value_domains.py
(writes fig_extreme_value_domains.png and .pdf). Journal format: 6.69 in wide, lettering of 8 pt or more, panels (a) and (b)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from extreme_value_domains import *

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
n = np.geomspace(.1, 1e-3, 25); MARK = np.array([.1, .01, .001])
TAILS = [("Weibull:\nedge, k = 2", edge(2, 100, 40), 60., 100.1, "#1f77a8", "-", "o"), ("Gumbel:\nGaussian", gaussian(60, 10), -10., 200., "#7a4a9c", "--", "s"),
         ("Gumbel:\nexponential", exponential(50, 6), 50., 400., "#2f8f6b", "-.", "^"), ("Fréchet:\npower law, ξ = 0.2", power(.2, 30, 50), 30., 3000., "#c4552d", ":", "D")]
LABEL = {"equilibrium": [(4.6, 97.5, "left"), (4.55, 73.5, "right"), (6.7, 91.6, "left"), (11.0, 82, "left")], "isolated": [(4.0, 104, "left"), (6.6, 72, "right"), (8.9, 97, "left"), (13.9, 84, "left")]}
fig, axes = plt.subplots(1, 2, figsize=(6.69, 3.5), sharex=True, sharey=True)
fig.subplots_adjust(left=.08, right=.985, bottom=.135, top=.9, wspace=.06)
for ax, (lim, fun), title, letter in zip(axes, LIMITS, ("Internal equilibrium", "Isolated sites"), "ab"):
    ax.axvspan(0, RT, color="#e6e6e6", lw=0); ax.text(RT / 2, 59, "s < 1", ha="center", va="center", color="#555555", rotation=90)
    for (name, G, lo, hi, col, ls, mk), (x0, y0, ha) in zip(TAILS, LABEL[lim]):
        E, f = grid(G, lo, hi); ax.plot(*fun(E, f, n), ls, color=col, lw=1.5); ax.plot(*fun(E, f, MARK), mk, color=col, mfc="white", ms=4.5, mew=1)
        ax.text(x0, y0, name, color=col, ha=ha, va="center", linespacing=1.05)
    top = 100 + (2 * RT if lim == "isolated" else 0); x = np.array([0, RT]); ax.plot(x, top - 2 * x, color="#1f77a8", lw=.7); ax.plot(0, top, "o", color="#1f77a8", ms=5, clip_on=False, zorder=5)
    ax.text(.45, top + 2.6, "E*", color="#1f77a8"); ax.set_title(title, fontsize=8.5); ax.set_xlabel("RT s (kJ mol$^{-1}$)"); ax.text(0 if letter == "b" else -.13, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9, weight="bold")
axes[0].set_ylabel("E$_r$ (kJ mol$^{-1}$)"); axes[0].set_xlim(0, 21); axes[0].set_xticks(range(0, 21, 5)); axes[0].set_ylim(54, 118)
if __name__ == "__main__": fig.savefig("fig_extreme_value_domains.png"); fig.savefig("fig_extreme_value_domains.pdf")
