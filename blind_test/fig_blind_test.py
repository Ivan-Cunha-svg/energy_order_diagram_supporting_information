"""Figure of the blind test. Reads blind_curves.npz, blind_key.json, blind_answers.json and requirements_sweep.json.
Usage: python3 fig_blind_test.py   (writes fig_blind_test.png and .pdf)
Journal format: 6.69 in wide, lettering of 8 pt or more, lines of 0.5 pt or more."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import protocol as P
from forward import SPEC

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.dpi": 600})
K, A, S = json.load(open("blind_key.json")), json.load(open("blind_answers.json")), {r[0]: r[1:] for r in json.load(open("requirements_sweep.json"))}
z = np.load("blind_curves.npz"); EQ, ISO = "#1f77a8", "#c4552d"
fig, ax = plt.subplots(2, 2, figsize=(6.69, 6.1), gridspec_kw=dict(left=.085, right=.985, top=.955, bottom=.08, wspace=.27, hspace=.36, width_ratios=(1, 1.12)))

# (a) the diagram itself for the first system of each limit with a resolved edge and k near 2
a = ax[0, 0]; R = P.R
for reg, col, mk, lab in (("isolated", ISO, "o", "isolated sites"), ("equilibrium", EQ, "s", "internal equilibrium")):
    i = min((i for i, s in enumerate(K) if s["regime"] == reg and A[i]["resolved"]), key=lambda i: abs(K[i]["k"] - 2.1) + abs(K[i]["Emax"] - 100) / 40)
    C = [(v[0, 0], v[1], v[2]) for v in (z[q].astype(float) for q in sorted(z.files) if q[:2] == f"{i:02d}")]
    q = P.plot_points(P.prepare(C, SPEC)[0], np.geomspace(.01, .2, 9)); x = R * q[:, 1] * q[:, 2]; f = A[i]
    a.plot(x, q[:, 3] - f["E"], mk, color=col, ms=4.5, mfc="white", label=lab)
    X = np.array([0, x.max() * 1.05]); shift = f["k"] * R * q[:, 1].mean() if reg == "isolated" else 0
    a.plot(X, shift - f["k"] * X, color=col, lw=1); print("example", reg, "system", i, "k true, read:", round(K[i]["k"], 2), round(f["k"], 2), " Emax true, read:", round(K[i]["Emax"], 1), round(f["E"], 1))
a.set_xlabel("RT s (kJ mol$^{-1}$)"); a.set_ylabel("E$_r$ − E$_{max}$ read (kJ mol$^{-1}$)", labelpad=1); a.legend(loc="lower left"); a.set_xlim(left=0)

E = [(s, o) for s, o in zip(K, A) if s["kind"] == "edge"]; G = [o for s, o in zip(K, A) if s["kind"] == "gauss"]
b = ax[0, 1]; b.plot([.8, 3.1], [.8, 3.1], color="0.35", lw=.9); b.fill_between([.8, 3.1], [.3, 2.6], [1.3, 3.6], color="0.93", lw=0, zorder=0)
c = ax[1, 0]; c.axhline(0, color="0.35", lw=.9)
for reg, col, mk, lab in (("isolated", ISO, "o", "isolated sites"), ("equilibrium", EQ, "s", "internal equilibrium")):
    v = np.array([(s["k"], o["k"], o["sk"], s["Emax"], o["E"], o["sE"], o["Er_low"]) for s, o in E if s["regime"] == reg and o["resolved"]])
    b.errorbar(v[:, 0], v[:, 1], v[:, 2], fmt=mk, color=col, ms=3.8, lw=.7, label=lab); c.errorbar(v[:, 3], v[:, 4] - v[:, 3], v[:, 5], fmt=mk, color=col, ms=3.8, lw=.7, label="line, " + lab)
    c.plot(v[:, 3], v[:, 6] - v[:, 3], mk, mfc="white", mec=col, ms=3.8, mew=.7, label="lowest coverage, " + lab)
v = np.array([(s["k"], o["k"], o["sk"]) for s, o in E if not o["resolved"]]); b.errorbar(v[:, 0], v[:, 1], v[:, 2], fmt="x", color="0.45", ms=5, lw=.7, label="edge not resolved")
b.set_xlabel("True k"); b.set_ylabel("k read"); b.set_xticks([1, 1.5, 2, 2.5, 3]); b.set_xlim(.9, 3.1); b.set_ylim(.6, 3.4); b.legend(loc="upper left")
c.set_xlabel("True E$_{max}$ (kJ mol$^{-1}$)"); c.set_ylabel("Read − true E$_{max}$ (kJ mol$^{-1}$)", labelpad=1); c.set_ylim(-24, 5.5); c.legend(loc="lower left", labelspacing=.25, handletextpad=.3)

d = ax[1, 1]; W = "window n = "; H = "heating rates "
rows = [("reference", "reference"), ("all errors ×2", "all errors x 2"), ("all errors ×3", "all errors x 3"), ("noise 1 % of the peak", "noise of the readings 1 % of the peak"), ("rate zero 1 % of the peak", "rate zero 1 % of the peak"),
        ("T of each curve ±0.5 K", "T of each curve 0.5 K"), ("T of each curve ±1 K", "T of each curve 1 K"), ("rates 0.1 and 10 K/s only", H + "0.1, 10"), ("rates 0.3 to 3 K/s", H + "0.3, 1, 3"), ("rates 1 and 3 K/s only", H + "1, 3"),
        ("0.1 < n < 0.2 only", W + "0.1 to 0.2"), ("0.2 < n < 0.4 only", W + "0.2 to 0.4"), ("1 % of the layer not counted", "last 0.01 of the layer not counted"), ("3 % of the layer not counted", "last 0.03 of the layer not counted")]
y = np.arange(len(rows))[::-1]; x = [100 * S[q][4] for _, q in rows]
d.axvline(x[0], color="0.35", lw=.8, ls=":"); d.hlines(y, 0, x, color="0.8", lw=1); d.plot(x, y, "o", color="k", ms=4.5); d.set_yticks(y, [r for r, _ in rows]); d.tick_params(axis="y", length=0)
d.set_xlim(0, 100); d.set_ylim(-.6, len(rows) - .4); d.set_xlabel("Fits within the criteria (%)")
p = d.get_position(); d.set_position([p.x0 + .135, p.y0, p.width - .14, p.height])
for q, l, dx in zip(ax.flat, "abcd", (-.16, -.13, -.16, -.62)): q.text(dx, 1.03, f"({l})", transform=q.transAxes, fontsize=9, fontweight="bold")
if __name__ == "__main__": fig.savefig("fig_blind_test.png"); fig.savefig("fig_blind_test.pdf")
