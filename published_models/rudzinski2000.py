"""Reanalysis of Rudzinski et al., Adv. Colloid Interface Sci. 84, 1 (2000).

They generate TPD curves of a surface with a uniform distribution of energies (50 to 100 kJ/mol), apply Arrhenius at fixed
coverage to four heating rates and find a plateau near 85 kJ/mol at low coverage (their Fig. 11). Here: (1) Fig. 11 is
reproduced with their equations 43, 44, 46 and 52; (2) with s = dln r/dln theta |_T, E_d + RT s = 100 kJ/mol, the edge;
(3) the same with the exact Langmuir model, without the condensation approximation.
Usage: python3 rudzinski2000.py   (seconds; also writes fig_rudzinski2000.png and .pdf)
"""
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import brentq

R = 8.314462e-3
EL, EM, W, KT = 50.0, 100.0, 50.0, 1e7           # kJ/mol; kJ/mol/min
KD = KT / (2 * R * 700)                            # 1/min, for the exact model
BETAS = (20.0, 40.0, 60.0, 80.0)                   # K/min (Fig. 9)
HERE = Path(__file__).parent

def fermi(x): return 1 / (1 + np.exp(np.clip(x, -700, 700)))
def chi_c(e, T): return (fermi((e - EM) / (R * T)) - fermi((e - EL) / (R * T))) / W
def coverage(e, T):
    return R * T / W * (np.logaddexp(0, (EM - e) / (R * T)) - np.logaddexp(0, (EL - e) / (R * T)))
def rate_ca(e, T): return KT * chi_c(e, T) * np.exp(-e / (R * T))
def rate_exact(e, T): return KD * np.exp(-e / (R * T)) * (1 - coverage(e, T))

def ramp_published(b):
    """eqs. 43, 44, 46; coverage from eq. 52 (1 - integral) and coverage of state."""
    T = np.linspace(300, 2200, 100001)
    e = solve_ivp(lambda t, y: KT / b * np.exp(-y / (R * t)), (300, 2200), [30.0], method="LSODA",
                  rtol=1e-11, atol=1e-11, t_eval=T).y[0]
    r = rate_ca(e, T); I = cumulative_trapezoid(r / b, T, initial=0)
    return T, r, 1 - I, coverage(e, T), I[-1], e

def ramp_exact(b, T0=350.0):
    def f(T, y):
        e, d = y[0], 1e-2
        return [(rate_exact(e, T) / b + (coverage(e, T + d) - coverage(e, T - d)) / (2 * d)) / chi_c(e, T)]
    end = lambda T, y: coverage(y[0], T) - 3e-4
    end.terminal = True
    e0 = brentq(lambda z: coverage(z, T0) - 0.99, 0, 70)
    s = solve_ivp(f, (T0, 2500), [e0], method="LSODA", rtol=1e-10, atol=1e-10, events=end, dense_output=True)
    T = np.linspace(T0, s.t[-1], 40001); e = s.sol(T)[0]
    return T, rate_exact(e, T), coverage(e, T)

def arrhenius(curves, th0):
    """E_d at fixed coverage across the heating rates, and the mean temperature."""
    x, y = [], []
    for T, r, th in curves:
        j = np.argmax(th <= 0) if (th <= 0).any() else len(th)
        o = np.argsort(th[:j]); x.append(np.interp(th0, th[:j][o], T[:j][o])); y.append(np.interp(th0, th[:j][o], np.log(r[:j])[o]))
    c = np.polyfit(1 / np.array(x), y, 1)
    return -R * c[0], np.mean(x), c[1] - np.log(th0)

def local_order(rate, th0, T, d=1e-2):
    e = brentq(lambda z: coverage(z, T) - th0, 0, 400)
    return (np.log(rate(e + d, T)) - np.log(rate(e - d, T))) / (np.log(coverage(e + d, T)) - np.log(coverage(e - d, T)))

def main():
    pub = [ramp_published(b) for b in BETAS]
    print("integral of -dtheta for each heating rate (should be 1):", np.round([p[4] for p in pub], 4))
    print("eps_c(593.817 K), beta=20: %.3f (their Fig. 1: 75)" % np.interp(593.817, pub[0][0], pub[0][5]))
    cases = {"eq. 52, as published": ([(p[0], p[1], p[2]) for p in pub], rate_ca),
             "coverage of state": ([(p[0], p[1], p[3]) for p in pub], rate_ca),
             "exact Langmuir": ([ramp_exact(b) for b in BETAS], rate_exact)}
    g = np.array([.003, .01, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9])
    res = {}
    for name, (c, rate) in cases.items():
        print(f"\n{name}\n theta   E_d    T     s   E_d+RTs   distribution")
        L = []
        for t in g:
            E, T, _ = arrhenius(c, t); s = local_order(rate, t, T); L.append((t, E, T, s))
            print(f"{t:6.3f} {E:6.1f} {T:5.0f} {s:5.2f} {E + R * T * s:8.2f} {EM - W * t:8.1f}")
        res[name] = np.array(L)
    dig = np.loadtxt(HERE / "data/rudzinski2000_fig11.csv", delimiter=",", skiprows=1)
    mod = np.array([arrhenius(cases["eq. 52, as published"][0], t)[0] for t in dig[:, 0]])
    print("\ndigitized Fig. 11 (theta from %.2f to %.2f) minus reproduction: mean %.2f, rms %.2f, max %.2f kJ/mol"
          % (dig[0, 0], dig[-1, 0], (dig[:, 1] - mod).mean(), np.sqrt(((dig[:, 1] - mod) ** 2).mean()), abs(dig[:, 1] - mod).max()))
    figure(dig, cases, res)

def figure(dig, cases, res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "mathtext.default": "regular", "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42, "savefig.dpi": 600})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.69, 3.1), layout="constrained")
    t = np.r_[np.linspace(.002, .03, 12), np.linspace(.04, .98, 60)]
    curve = lambda name: np.array([arrhenius(cases[name][0], q)[0] for q in t])
    a.plot([0, 1], [EM, EL], color="#6B6B6B", ls="--", lw=1.2, label="true distribution")
    a.plot(dig[::3, 0], dig[::3, 1], "o", ms=3.8, mfc="none", color="#444444", label="published Fig. 11")
    a.plot(t, curve("eq. 52, as published"), color="#C2541D", lw=1.6, label="reproduction")
    a.plot(t, curve("exact Langmuir"), color="#1F5FA8", lw=1.6, ls="-.", label="exact Langmuir")
    a.set(xlabel="Coverage n", ylabel="E$_r$ (kJ mol$^{-1}$)", xlim=(-.02, 1.02), ylim=(47, 104))
    a.legend(loc="lower left")
    x = np.linspace(0, 47, 2); b.plot(x, EM - x, color="#6B6B6B", lw=1, label="E$_r$ + RT s = 100 kJ mol$^{-1}$")
    for name, col, mk, lab in (("coverage of state", "#C2541D", "o", "published model"), ("exact Langmuir", "#1F5FA8", "s", "exact Langmuir")):
        q = res[name]; q = q[q[:, 0] >= .01]; b.plot(R * q[:, 2] * q[:, 3], q[:, 1], mk, ms=4.5, mfc="none", color=col, label=lab)
    b.annotate("n = 0.01", (R * 1036 * 2.0, 83.1), (3, 72), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6))
    b.annotate("n = 0.9", (45.0, 55.0), (33, 51), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6))
    b.set(xlabel="RT s (kJ mol$^{-1}$)", ylabel="E$_r$ (kJ mol$^{-1}$)", xlim=(-1, 48), ylim=(47, 104)); b.legend(loc="upper right")
    for ax, l in ((a, "a"), (b, "b")): ax.set_title(f"({l})", loc="left", fontweight="bold", fontsize=9, x=-.14)
    fig.savefig(HERE / "fig_rudzinski2000.png"); fig.savefig(HERE / "fig_rudzinski2000.pdf")
    return fig

if __name__ == "__main__":
    main()
