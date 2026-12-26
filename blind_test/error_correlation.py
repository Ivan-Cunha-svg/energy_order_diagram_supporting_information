"""Errors of the points of the diagram: how far are the errors of E_r and of RT s correlated, and in which direction?

Both numbers come from one regression of ln r on ln n and 1/T. Within one desorption curve n falls while T rises, so the two variables are
correlated and the errors of the two slopes too. If the data were a single curve, any change of the two that keeps ln r along the curve
would fit equally well: dE_r/d(RT s) = -(1/T) dln n/d(1/T) = T |dln n/dT|, a large positive slope, about E_r/RT at the maximum of a first-order
curve. The line of the law has the slope -k.
System: k = 2, Emax = 100, W = 40 kJ/mol, nu = 1e13 /s, the heating rates and errors of the blind test, 300 draws of the errors.
Printed for each coverage: s.d. of E_r and RT s, their correlation, slope of the long axis of the cloud of errors, and T |dln n/dT|.
Usage: python3 error_correlation.py > error_correlation_output.txt      (a minute)
"""
import numpy as np
import forward as F, protocol as P

R = F.R; NS = np.array([.01, .02, .05, .1, .2])

def cloud(regime, draws=300):
    s = dict(kind="edge", regime=regime, k=2., b=1., Emax=100., W=40., nu=1e13); C = F.exact(s); rng = np.random.default_rng(11); out = []
    clean = P.plot_points(P.prepare([(b, T, r) for b, _, T, r in C], F.SPEC)[0], NS); T, r = C[2][2:]; n = np.append(np.cumsum(((r[1:] + r[:-1]) / 2 * np.diff(T))[::-1])[::-1], 0); l = np.log(n[:-1] + 1e-30)
    lever = [clean[i, 1] * abs(np.interp(-np.log(q), -l, np.gradient(l, T[:-1]))) for i, q in enumerate(NS)]
    for _ in range(draws):
        p = P.plot_points(P.prepare(F.instrument(C, rng), F.SPEC)[0], NS); v = np.full((len(NS), 2), np.nan)
        for q in p: i = np.argmin(abs(NS - q[0])); v[i] = R * q[1] * q[2], q[3]
        out.append(v)
    return clean, np.array(out), lever

if __name__ == "__main__":
    for regime in ("equilibrium", "isolated"):
        clean, D, lever = cloud(regime); top = 100 + (regime == "isolated") * 2 * R * clean[:, 1]
        print(regime, "\n  n      T0    RT s   E_r    s.d. RT s  s.d. E_r  correlation  long axis  T|dln n/dT|   s.d. of E_r + 2RT s   its mean - E*")
        for i, n in enumerate(NS):
            v = D[:, i][np.isfinite(D[:, i, 0])]; c = np.cov(v.T); w, U = np.linalg.eigh(c); a = U[:, 1]; S = v[:, 1] + 2 * v[:, 0]
            print(f"  {n:<5g} {clean[i, 1]:5.0f} {R * clean[i, 1] * clean[i, 2]:6.2f} {clean[i, 3]:7.2f} {c[0, 0] ** .5:8.3f} {c[1, 1] ** .5:9.2f} {c[0, 1] / (c[0, 0] * c[1, 1]) ** .5:11.2f} {a[1] / a[0]:11.1f} {lever[i]:11.1f} {S.std():15.2f} {S.mean() - top[i]:18.2f}")
        q = np.nanmean(D, 0); b = [np.polyfit(d[:, 0], d[:, 1], 1)[0] for d in D if np.isfinite(d).all()]
        print(f"  straight line through the five points: slope {np.polyfit(q[:, 0], q[:, 1], 1)[0]:.2f} for the mean points; {np.mean(b):.2f} (s.d. {np.std(b):.2f}) over the draws; -k = -2")
