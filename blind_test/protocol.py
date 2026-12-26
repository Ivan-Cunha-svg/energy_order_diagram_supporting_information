"""Protocol of the energy-order diagram for a set of desorption curves. It knows the readings and the declared errors of the
instrument, nothing else.

1. Rate zero from the last tenth of each curve; coverage n(T) = area from T to the end, divided by the area of the full layer.
2. Exchange between sites, from the curves with a lower initial coverage: compared with the full layer at the same (n, T), as
   for a layer in equilibrium, and at the same T after division by the initial coverage, as for isolated sites filled at random.
3. The line E_r + kRT s = E* in integrated form. Its general solution is
       ln r = -E*/RT + F(n/T^k)              layer in internal equilibrium, E* = Emax
       ln r = -Emax/RT + k ln T + F(n/T^k)   isolated sites
   with F free: all heating rates collapse on one curve for the right (k, Emax). F is a cubic spline; Emax is linear; k is
   scanned. Errors of T of each curve and the lag common to all enter as parameters with their declared size.
4. Errors: the declared errors of the instrument are added once more to the readings (40 draws) and the whole reduction is
   repeated; the shift of the result when the window is cut from n < 0.20 to n < 0.10 is added, and so is a floor (8 % of k,
   1 % of Emax) for the part of the distribution that is not a pure power law. The floor was set on the training systems.
   Emax and k are reported only if k < 3.5 and its error before the floor is < 0.5; otherwise the answer is "no edge resolved".
5. Points of the diagram itself (s, E_r) from local regressions, for the figure and for the check of the line.
"""
import numpy as np
from scipy.interpolate import BSpline

R = 8.314462618e-3
N_LO, N_HI, N_CUT, KS = 0.004, 0.20, 0.10, np.arange(0.2, 6.01, 0.1)
FLOOR_K, FLOOR_E = 0.08, 0.01


def reduce(curve, spec):
    b, T, r = curve; m = max(len(T) // 10, 8); r = r - r[-m:].mean(); d = np.diff(T)
    n = np.append(np.cumsum(((r[1:] + r[:-1]) / 2 * d / b)[::-1])[::-1], 0)
    pk = r.max(); left = (T[-1] - T) / b
    sr = np.hypot(spec["white"] * pk, spec["zero"] * pk * np.minimum(2 * left * b / (T[-1] - T[0]) + .1, 1.))
    sn = spec["zero"] * pk * left * left * b / (T[-1] - T[0]) + spec["white"] * pk * np.sqrt(left * np.median(d) / b)
    return dict(b=b, T=T, r=r, n=n, tot=n[0], sr=sr, sn=sn)


def at(c, n0):
    """T and ln r at coverage n0: local quadratic fits in ln n"""
    m = (c["r"] > 5 * c["sr"]) & (c["n"] > 0)
    l = np.log(np.where(m, c["n"], 1)) - np.log(n0); i = np.where(m)[0]; i = i[np.argsort(abs(l[i]))[:7]]
    if len(i) < 7 or not l[i].min() < 0 < l[i].max(): return None
    return np.polyfit(l[i], c["T"][i], 2)[-1], np.polyfit(l[i], np.log(c["r"][i]), 2)[-1]


def exchange(full, low, spec):
    """mean ln-rate differences from the two limits; verdict"""
    ref = min(full, key=lambda c: abs(np.log(c["b"] / low[0]["b"]))); deq, diso = [], []
    for c in low:
        for f in (.5, .3, .15):
            p = at(c, f * c["tot"]); q = [at(x, f * c["tot"]) for x in full]; q = [x for x in q if x]
            if p is None or len(q) < 3: continue
            x = np.array([1 / a for a, _ in q]); g = np.polyfit(x - 1 / p[0], [y for _, y in q], min(2, len(q) - 2)); E = -g[-2] * R
            deq.append((p[1] - g[-1], E / (R * p[0] ** 2)))
            j = np.interp(p[0], ref["T"], ref["n"]) * c["tot"]
            diso.append((np.log(f * c["tot"] / max(j, 1e-9)), E / (R * p[0] ** 2)))
    if not deq: return "undecided", np.nan, np.nan
    sg = lambda v: np.mean([abs(a) for a, _ in v]) / np.hypot(1.5 * spec["scale"], 1.5 * spec["tcurve"] * np.mean([e for _, e in v]))
    a, b = sg(deq), sg(diso)
    return ("equilibrium" if a < 3 < b and a < b / 2 else "isolated" if b < 3 < a and b < a / 2 else "undecided"), a, b


def points(full, n_lo=N_LO, n_hi=N_HI):
    P = []
    for i, c in enumerate(full):
        m = (c["n"] < n_hi) & (c["n"] > n_lo) & (c["r"] > 10 * c["sr"]) & (c["n"] > 10 * c["sn"])
        P.append(np.c_[np.full(m.sum(), i), np.full(m.sum(), c["b"]), c["T"][m], np.log(c["r"][m] / c["tot"]), np.log(c["n"][m] / c["tot"]), c["sr"][m] / c["r"][m], c["sn"][m] / c["n"][m]])
    return np.concatenate(P)


def collapse(P, regime, spec, nk=5, ks=KS):
    """scan of k; returns k, Emax, their standard errors, chi2 per degree of freedom"""
    c, b, T, y, l, sr, sn = P.T; u = 1 / (R * T); u0 = u.mean(); nc = int(c.max()) + 1
    s0 = np.polyfit(l, y, 1)[0]; w = 1 / np.sqrt(sr ** 2 + (max(s0, 1) * sn) ** 2 + 4e-6)
    A = np.c_[u, np.ones(len(u)), l]; E0 = np.clip(-np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0][0], 20, 400)
    dT = E0 / (R * T ** 2); N = [(c == i) * dT * spec["tcurve"] for i in range(nc)] + [b * dT * spec["tlag"]]; pr = np.eye(len(N))
    chi, Es, vE = [], [], []
    for k in ks:
        z = l - k * np.log(T / 300); t = np.quantile(z, np.linspace(0, 1, nk)); t = np.r_[[t[0] - 1e-9] * 3, t[0] - 1e-9, t[1:-1], [t[-1] + 1e-9] * 4]
        X = np.c_[-(u - u0), BSpline.design_matrix(z, t, 3).toarray(), np.array(N).T]; Y = y - (k * np.log(T / 300) if regime == "isolated" else 0)
        G = np.vstack([X * w[:, None], np.c_[np.zeros((len(N), X.shape[1] - len(N))), pr]]); q = np.r_[Y * w, np.zeros(len(N))]
        sc = np.sqrt((G * G).sum(0)) + 1e-300; H = G / sc; V = np.linalg.inv(H.T @ H + 1e-11 * np.eye(len(sc))); p = V @ (H.T @ q)
        chi.append(((q - H @ p) ** 2).sum()); Es.append(p[0] / sc[0]); vE.append(V[0, 0] / sc[0] ** 2)
    chi, Es, vE = map(np.array, (chi, Es, vE)); i = int(np.clip(chi.argmin(), 2, len(ks) - 3)); j = slice(i - 2, i + 3)
    a2, a1, _ = np.polyfit(ks[j] - ks[i], chi[j], 2); d = np.clip(-a1 / (2 * a2), -.1, .1) if a2 > 0 else 0.; k = ks[i] + d
    f2 = max(chi[i] / (len(y) - nk - 4), 1.); sk = np.sqrt(f2 / a2) if a2 > 0 else np.inf
    dE = np.polyfit(ks[j], Es[j], 1)[0]; E = np.interp(k, ks, Es)
    return dict(k=k, E=E, sk=sk, sE=np.sqrt(f2 * vE[i] + (dE * sk) ** 2 + (E * spec["tgain"]) ** 2), chi2=chi[i] / (len(y) - nk - 4), n=len(y), edge=chi.argmin() in (0, len(ks) - 1))


def plot_points(full, ns=np.geomspace(.006, .4, 14), h=.35):
    """s and E_r at the mean temperature of the curves at each coverage"""
    out = []
    P = points(full, 1e-3, .8); c, b, T, y, l, sr, sn = P.T
    for n0 in ns:
        m = abs(l - np.log(n0)) < h
        if m.sum() < 12 or len(set(c[m])) < 3: continue
        T0 = 1 / np.mean(1 / T[m]); x = l[m] - np.log(n0); w = 1 / np.hypot(sr[m], .01)
        A = np.c_[np.ones(m.sum()), x, -(1 / T[m] - 1 / T0) / R, x * x]
        p, *_ = np.linalg.lstsq(A * w[:, None], y[m] * w, rcond=None); out.append((n0, T0, p[1], p[2]))
    return np.array(out)


def disturb(curves, rng, spec):
    """the declared errors once more, on the readings"""
    g, lag, out = rng.normal(0, spec["tgain"]), rng.normal(0, spec["tlag"]), []
    for b, T, r in curves:
        pk = r.max(); x = np.linspace(-1, 1, len(T))
        out.append((b, T * (1 + g) + lag * b + rng.normal(0, spec["tcurve"]), r * (1 + rng.normal(0, spec["scale"]))
                    + pk * (rng.normal(0, spec["white"], len(T)) + rng.normal(0, spec["zero"]) + rng.normal(0, spec["zero"]) * x)))
    return out


def prepare(curves, spec):
    """full layers: area within 15 % of the largest; coverage 1 for each of them"""
    C = [reduce(c, spec) for c in curves]; top = max(c["tot"] for c in C)
    full = [c for c in C if c["tot"] > .85 * top]; low = [c for c in C if c["tot"] <= .85 * top]; s = np.mean([c["tot"] for c in full])
    for c in full + low:
        q = c["tot"] if c["tot"] > .85 * top else s
        for a in ("r", "n", "sr", "sn", "tot"): c[a] = c[a] / q
    return full, low


def analyse(curves, spec, nboot=40, rng=None):
    full, low = prepare(curves, spec); reg, a, b = exchange(full, low, spec) if low else ("undecided", np.nan, np.nan)
    out = dict(regime=reg, dev_eq=a, dev_iso=b)
    if reg == "undecided": return out
    fit = lambda f, hi=N_HI: collapse(points(f, n_hi=hi), reg, spec)
    m = fit(full); c = fit(full, N_CUT); rng = rng or np.random.default_rng(0)
    B = [(lambda q: (q["k"], q["E"]))(fit(prepare(disturb(curves, rng, spec), spec)[0])) for _ in range(nboot)] if nboot else [(m["k"], m["E"])]
    sk, sE = np.std(B, 0); dk, dE = c["k"] - m["k"], c["E"] - m["E"]
    q = plot_points(full); out.update(m, cut_k=c["k"], cut_E=c["E"], stat_k=sk, stat_E=sE, resolved=bool(m["k"] < 3.5 and np.hypot(sk, dk) < .5 and not m["edge"]),
        sk=np.sqrt(sk ** 2 + dk ** 2 + (FLOOR_K * m["k"]) ** 2), sE=np.sqrt(sE ** 2 + dE ** 2 + (FLOOR_E * m["E"]) ** 2),
        n_low=q[0, 0], T_low=q[0, 1], s_low=q[0, 2], Er_low=q[0, 3])
    return {a: (v.item() if hasattr(v, "item") else v) for a, v in out.items()}
