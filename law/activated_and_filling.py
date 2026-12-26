"""Two statements of the theory section, checked by quadrature on a power-law edge (Emax = 100 kJ/mol, 300 K, nu = 1e13 /s).

1) Activated adsorption, E_d = alpha E: the intercept E* of E_r + kRT s = E*. Isolated sites: alpha Emax + kRT for any alpha.
   Layer in internal equilibrium: also alpha Emax + kRT when (1 - alpha) W >> RT, but Emax when alpha = 1, where the rate
   carries a factor 1 - n, so that E_r + kRT [s + n/(1 - n)] = Emax at any n within the power law.
2) Isolated sites filled at random up to n0: ln[r_n0(n)/r_1(n)] = (mean s - 1) ln(1/n0), with the mean of s of the full layer
   over ln n between n and n/n0.
3) Exponential tail of decay energy e: RT s = alpha e + RT for isolated sites; in internal equilibrium the same, except
   RT s = e for alpha = 1.
Usage: python3 activated_and_filling.py   (seconds)
"""
import numpy as np

R = 8.314462618e-3; EMAX, NU, T0 = 100., 1e13, 300.; RT = R * T0
u, w0 = np.polynomial.legendre.leggauss(1200); X = ((u + 1) / 2) ** 2; WX = w0 * (u + 1)        # x = (Emax - E)/W on (0, 1)


def curve(E, f, T, alpha, limit):
    """ln n (rising) and ln r of a full layer that empties at T"""
    kap = NU * np.exp(-alpha * E / (R * T))
    if limit == "isolated":
        t = np.geomspace(1e-3 / kap.max(), 60 / kap.min(), 6000)[::-1]; y = np.exp(-np.outer(t, kap))
    else:
        z = np.linspace(-20 - E.max() / (R * T), 14 - E.min() / (R * T), 6000); y = 1 / (1 + np.exp(-np.clip(z[:, None] + E / (R * T), -700, 700)))
    n, r = y @ f, (y * kap) @ f; m = (n > 1e-8) & (n < .98); return np.log(n[m]), np.log(r[m])


def s_Er(E, f, alpha, limit, n, h=.03, dT=2.):
    l = np.log(n); g = lambda T, l: np.interp(l, *curve(E, f, T, alpha, limit))
    return (g(T0, l + h) - g(T0, l - h)) / (2 * h), -R * (g(T0 + dT, l) - g(T0 - dT, l)) / (1 / (T0 + dT) - 1 / (T0 - dT))


def edge(k, W): f = WX * X ** (k - 1); return EMAX - W * X, f / f.sum()


if __name__ == "__main__":
    n = np.array([.2, .1, .03, .01, .003]); np.set_printoptions(suppress=True, linewidth=150)
    print("1) (E_r + kRT s - alpha Emax)/kRT at n =", n)
    for k in (1, 2, 3):
        for limit, al in [("isolated", 1.), ("isolated", .7), ("equilibrium", .5), ("equilibrium", .7), ("equilibrium", .9), ("equilibrium", 1.)]:
            s, Er = s_Er(*edge(k, 40.), al, limit, n); d = (Er + k * RT * s - al * EMAX) / (k * RT)
            print(f"  k={k} {limit:11s} alpha={al:.1f}  s {np.round(s, 2)}  {np.round(d, 3)}" + (f"  with n/(1-n) added: {np.round(d + n / (1 - n), 3)}" if limit == "equilibrium" and al == 1 else ""))
    print("   internal equilibrium, k = 2, W = 80 kJ/mol, n = 0.01: (1 - alpha) W/RT and the same quantity")
    for al in (1, .99, .95, .9, .8, .7, .5):
        s, Er = s_Er(*edge(2, 80.), al, "equilibrium", np.array([.01])); print(f"  alpha={al:<5g} {(1 - al) * 80 / RT:5.1f}  {((Er + 2 * RT * s - al * EMAX) / (2 * RT))[0]:.3f}")
    print("2) isolated sites filled at random, n = 0.3 n0: ln(r_n0/r_1) direct, and (mean s - 1) ln(1/n0)")
    for k in (1, 2, 3):
        E, f = edge(k, 40.); l, q = curve(E, f, T0, 1., "isolated"); g = np.linspace(0, 1, 2001)
        for n0 in (.5, .25, .1):
            kap = NU * np.exp(-E / RT); t = np.geomspace(1e-3 / kap.max(), 60 / kap.min(), 6000)[::-1]; Y = n0 * np.exp(-np.outer(t, kap))
            a = np.log(.3 * n0); low = np.interp(a, np.log(Y @ f + 1e-300), np.log((Y * kap) @ f + 1e-300))
            x = a - g * np.log(n0); s = np.interp(x, l, np.gradient(q, l)); mean = np.trapezoid(s, g)
            print(f"  k={k} n0={n0:<5g} {low - np.interp(a, l, q):.3f}  {(mean - 1) * np.log(1 / n0):.3f}   mean s {mean:.2f}")
    print("3) exponential tail from 40 kJ/mol, decay energy 6 kJ/mol: RT s at n =", n[1:])
    E = np.linspace(40, 220, 12001); f = np.exp(-(E - 40) / 6.); f /= f.sum()
    for limit, al in [("isolated", 1.), ("isolated", .7), ("equilibrium", .5), ("equilibrium", 1.)]:
        s, _ = s_Er(E, f, al, limit, n[1:]); print(f"  {limit:11s} alpha={al:.1f}  {np.round(RT * s, 3)}   expected {6. if limit == 'equilibrium' and al == 1 else al * 6 + RT:.3f}")
