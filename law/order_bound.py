"""Bound s >= 1 between isolated sites and internal equilibrium, at any coverage (Sec. S2). Usage: python3 order_bound.py  (about five minutes)

1. Exchange with every site (through the gas, or by hops to any site). Random sets of sites, prepared in three ways at the temperature of the
   experiment: in equilibrium, filled at random, or dosed from the clean surface at constant pressure for a finite time. Smallest order along one
   desorption curve, and between two initial coverages at equal times. Control: sites filled from the strongest down.
   Under linear heating, order between two initial coverages with exchange through the gas, for layers prepared at a lower temperature.
   One step of the proof in discrete time, on random distributions of ages.
   Activated adsorption (sticking that depends on the site), not covered by the proof: order along one curve.
2. Hops between neighbors only. Exact master equation of a few sites with at most one molecule each and detailed balance: a counterexample, s < 1
   without any interaction, and how far below one the order can go.
3. Low coverage, hops between any sites with detailed balance, site-dependent sticking: layers in equilibrium or dosed from the gas for any time.

Time is in units of the inverse of the largest desorption constant."""
import os
import warnings
from multiprocessing import Pool
os.environ["OMP_NUM_THREADS"] = "1"                                                             # one thread per process
import numpy as np
from mpmath import mp, mpf
from scipy.integrate import solve_ivp
from scipy.linalg import expm

warnings.filterwarnings("ignore")


# ---- 1. exchange with every site ----------------------------------------------------------------------------------------------------------------
def curve(kap, m, y0, X, mode, t_eval=None, tol=1e-8):
    """dy/dt = -kap y c + p (1 - y); m: fraction of sites. gas: c = 1, p = X r; hops: c = 1 + X(1-n), p = X <kap y>. State: ln y and g = -dln y/dt."""
    M = len(kap)

    def parts(y):
        n, rd = m @ y, (m * kap) @ y
        A = 1 + X * (1 - n)
        return n, rd, A, (1.0, X * rd / A) if mode == "gas" else (A, X * rd)

    def f(t, z):
        y, g = np.exp(z[:M]), z[M:]
        n, rd, A, (c, p) = parts(y)
        v = y * g                                                  # v = -dy/dt
        dn, drd = -(m @ v), -((m * kap) @ v)
        dA = -X * dn
        dc, dp = (0.0, X * (drd / A - rd * dA / A**2)) if mode == "gas" else (dA, X * drd)
        return np.concatenate([-g, kap * dc - dp * (1 / y - 1) - p * g / y])    # g = kap c - p (1 - y)/y

    n, rd, A, (c, p) = parts(y0)
    z0 = np.concatenate([np.log(y0), kap * c - p * (1 / y0 - 1)])
    stop = lambda t, z: np.log(m @ np.exp(z[:M]) / n) + 5
    stop.terminal = True
    end = 1e12 if t_eval is None else t_eval[-1]
    S = solve_ivp(f, (0, end), z0, method="Radau", rtol=tol, atol=tol * 1e-2, first_step=1e-9, t_eval=t_eval, events=None if t_eval is not None else stop)
    y, g = np.exp(S.y[:M]).T, S.y[M:].T
    n, rd = y @ m, y @ (m * kap)
    A = 1 + X * (1 - n)
    r = rd / A if mode == "gas" else rd
    dlnr = -(y * g) @ (m * kap) / rd - (X * ((y * g) @ m) / A if mode == "gas" else 0)
    return S.t, n, r, dlnr / (-((y * g) @ m) / n)


def one(seed):
    rng = np.random.default_rng(seed)
    M = rng.integers(2, 7)
    kap = np.exp(-rng.uniform(0, rng.choice([1, 4, 12]), M)); kap /= kap.max()
    m = rng.dirichlet(np.full(M, rng.choice([0.1, 1.0])));  m = np.maximum(m, 1e-9); m /= m.sum()
    X, lam = np.exp(rng.uniform(-3, 10)), np.exp(rng.uniform(-10, 4))
    n0, td = rng.uniform(0.02, 0.98), np.exp(rng.uniform(-3, 6))
    layer = {"equilibrium": lambda q: q * lam / (kap + q * lam), "random": lambda q: np.full(M, q * n0),
             "constant pressure": lambda q: q * lam / (kap + q * lam) * -np.expm1(-(kap + q * lam) * td)}
    order, left = np.argsort(kap), n0
    w = np.full(M, 1e-6)
    for i in order:
        w[i] = np.clip(left / m[i], 1e-6, 1 - 1e-6); left = max(left - m[i], 0)
    layer["strongest first"] = lambda q: w
    out = {}
    for mode in ("gas", "hops"):
        for name, y0 in layer.items():
            try:
                t, n, r, s = curve(kap, m, y0(1.0), X, mode)
                sd = np.nan
                if name != "strongest first":
                    te = t[(n > 0.02 * n[0])][::3]
                    a, b = curve(kap, m, y0(1.0), X, mode, te), curve(kap, m, y0(0.8), X, mode, te)
                    dn = np.log(a[1] / b[1])
                    if (dn > 1e-3).any(): sd = (np.log(a[2] / b[2]) / dn)[dn > 1e-3].min()      # doses that still differ by more than 0.1 %
                out[mode, name] = (s.min(), sd)
            except Exception:
                out[mode, name] = (np.nan, np.nan)
    return out


def heating(seed):
    """Two initial coverages, same preparation at 100 to 250 K, then the same heating rate with exchange through the gas: smallest order between doses."""
    rng = np.random.default_rng(1000 + seed)
    M, R = rng.integers(2, 7), 8.314e-3
    E = rng.uniform(60, 60 + rng.choice([5, 20, 60]), M)
    m = np.maximum(rng.dirichlet(np.full(M, rng.choice([0.1, 1.0]))), 1e-9); m /= m.sum()
    X, beta, Tp, n0 = np.exp(rng.uniform(-3, 10)), 10**rng.uniform(-1, 1), rng.uniform(100, 250), rng.uniform(0.05, 0.95)
    kap = lambda T: 1e13 * np.exp(-E / R / T)

    x = (80 - E) / R / Tp
    ln_eq = lambda mu: -np.logaddexp(0, x - mu)                     # ln of the occupancy in equilibrium at Tp

    def cold(n):                                                    # ln y at coverage n, by bisection in the chemical potential
        lo, hi = -200.0, 200.0
        for _ in range(100):
            mu = (lo + hi) / 2
            lo, hi = (mu, hi) if m @ np.exp(ln_eq(mu)) < n else (lo, mu)
        return ln_eq(mu)

    def f(T, u):
        y, k = np.exp(u), kap(T)
        p = X * ((m * k) @ y) / (1 + X * (1 - m @ y))
        return (-k + p * np.expm1(-u)) / beta

    out = []
    for prepare in (cold, lambda n: np.full(M, np.log(n))):
        S = []
        for n in (n0, 0.8 * n0):
            gone = lambda T, u: np.log(m @ np.exp(u)) + 10
            gone.terminal = True
            sol = solve_ivp(f, (Tp, 700), prepare(n), method="Radau", rtol=1e-9, atol=1e-11, t_eval=np.arange(Tp, 700, 2.0), events=gone)
            y, T = np.exp(sol.y), sol.t
            S.append((m @ y, (m @ (np.array([kap(x) for x in T]).T * y)) / (1 + X * (1 - m @ y))))
        j = min(len(S[0][0]), len(S[1][0])); S = [(n[:j], r[:j]) for n, r in S]
        dn = np.log(S[0][0] / S[1][0]); ok = (dn > 1e-3) & (S[1][0] > 1e-4)
        out.append((np.log(S[0][1] / S[1][1])[ok] / dn[ok]).min() - 1)
    return out


def activated(seed):
    """kap = a^alpha, sticking kap/a, a = exp(-E/RT): smallest order along one curve from equilibrium, exchange through the gas."""
    rng = np.random.default_rng(seed)
    M, al = rng.integers(2, 6), rng.choice([0.3, 0.5, 0.8])
    a = np.exp(-rng.uniform(0, rng.choice([1, 4, 10]), M)); a /= a.max()
    k, S = a**al, a**(al - 1)
    m = np.maximum(rng.dirichlet(np.full(M, rng.choice([0.1, 1.0]))), 1e-9); m /= m.sum()
    X, lam = np.exp(rng.uniform(-6, 8)), np.exp(rng.uniform(-10, 4))

    def F(y):
        rd, A = (m * k) @ y, 1 + X * (m * S) @ (1 - y)
        return -k * y + X * rd / A * S * (1 - y), rd, A
    y0 = lam / (a + lam)
    stop = lambda t, u: np.log(m @ np.exp(u) / (m @ y0)) + 4
    stop.terminal = True
    sol = solve_ivp(lambda t, u: F(np.exp(u))[0] / np.exp(u), (0, 1e12), np.log(y0), method="Radau", rtol=1e-9, atol=1e-11, events=stop, first_step=1e-9)
    s = []
    for u in sol.y.T:
        y = np.exp(u); d, rd, A = F(y)
        s.append((m @ y) * ((m * k) @ d / rd + X * (m * S) @ d / A) / (m @ d))
    return min(s) - 1


def age_step(cases=20000):
    """One time step for two layers, the second one older (smaller hazard at every age) and with fewer arrivals per departure. Returns the smallest
    growth with age of the ratio of their survival functions after the step, minus one, when the probability of leaving falls or rises with the age."""
    rng, worst = np.random.default_rng(1), [np.inf, np.inf]
    for _ in range(cases):
        M = rng.integers(2, 9)
        r = np.sort(rng.uniform(0, 1, M))[::-1]
        h = rng.uniform(0, 1, M)
        d = np.exp(np.sort(rng.uniform(-3, 3, 2)))[::-1]
        for k, q in enumerate((r, r[::-1])):
            W = []
            for hazard, delta in ((h, d[0]), (h * rng.uniform(0, 1, M), d[1])):
                w = np.cumprod(np.append(1, 1 - hazard[:-1])) * np.append(hazard[:-1], 1)       # the last age holds the rest
                left = np.cumsum(((1 - q) * w)[::-1])[::-1]
                W.append(np.append(left[0] + delta * (q @ w), left))
            ratio = W[1] / W[0]
            worst[k] = min(worst[k], (ratio[1:] / ratio[:-1]).min() - 1)
    return worst


# ---- 2. hops between neighbors, exact ------------------------------------------------------------------------------------------------------------
def three_sites():
    """Site B - site A - weak site; hop constant from i to j = c_ij kap_i, so that detailed balance holds. Exact arithmetic with 40 digits."""
    mp.dps = 40
    kap = [mpf("0.0009"), mpf("0.0013"), mpf(1)]
    c = {(0, 1): mpf(11), (0, 2): mpf(1100)}
    c.update({(j, i): v for (i, j), v in c.items()})
    L = mp.zeros(8)
    for q in range(8):
        for i in range(3):
            if q >> i & 1:
                L[q ^ 1 << i, q] += kap[i]; L[q, q] -= kap[i]
                for j in range(3):
                    if (i, j) in c and not q >> j & 1:
                        L[q ^ 1 << i ^ 1 << j, q] += c[i, j] * kap[i]; L[q, q] -= c[i, j] * kap[i]
    P, N = mp.zeros(8, 1), mp.matrix([[bin(q).count("1") for q in range(8)]])
    P[7] = 1
    print("three sites, all full at t = 0: kap = 0.0009 (A), 0.0013 (B), 1 (weak); c(A,B) = 11, c(A,weak) = 1100")
    for t in (1, 5, 10, 20, 50, 100, 200, 500, 1000, 3000):
        Q = mp.expm(L * t) * P
        n, dn, d2n = (N * Q)[0], (N * L * Q)[0], (N * L * L * Q)[0]
        print(f"   t = {t:5d}   molecules left {float(n):7.4f}   s = {float(n * d2n / dn**2):10.5f}")


def three_sites_doses():
    """The same sites, equilibrium layers at two pressures, compared at equal times."""
    kap, best = np.array([0.0009, 0.0013, 1.0]), (9,)
    c = np.array([[0, 11, 1100], [11, 0, 0], [1100, 0, 0]], float)
    B = (np.arange(8)[:, None] >> np.arange(3)) & 1
    L = np.zeros((8, 8))
    for q in range(8):
        for i in np.flatnonzero(B[q]):
            L[q ^ 1 << i, q] += kap[i]
            for j in np.flatnonzero(B[q] == 0): L[q ^ 1 << i ^ 1 << j, q] += c[i, j] * kap[i]
    L -= np.diag(L.sum(0)); N = B.sum(1); w = -(N @ L)
    P0 = lambda lam: np.prod(np.where(B, lam / (kap + lam), kap / (kap + lam)), 1)
    for lam in 10**np.arange(-4, 1.1, 0.5):
        for t in (0, 10, 30, 100, 300, 1000):
            a, b = expm(L * t) @ P0(lam), expm(L * t) @ P0(0.8 * lam)
            best = min(best, (np.log((w @ a) / (w @ b)) / np.log((N @ a) / (N @ b)), N @ a, lam, t))
    print("   between two doses in equilibrium: smallest s = %.4f with %.2f molecules left (pressure %.1e, t = %d)" % best)


def gate(m, z, kA, kB, cB, cw):
    """Site A linked to z weak sites (also linked to one another) and to m sites B, which are linked to A only. Lumped exact master equation from the
    full layer. Returns the smallest s and the number of molecules left there."""
    S = [(a, j, l) for a in (0, 1) for j in range(m + 1) for l in range(z + 1)]
    ix, L = {s: i for i, s in enumerate(S)}, np.zeros((len(S),) * 2)

    def add(s, t, rate):
        if rate > 0:
            L[ix[t], ix[s]] += rate; L[ix[s], ix[s]] -= rate
    for a, j, l in S:
        if a: add((a, j, l), (0, j, l), kA)
        if j: add((a, j, l), (a, j - 1, l), j * kB)
        if l: add((a, j, l), (a, j, l - 1), l)
        if a and j < m: add((a, j, l), (0, j + 1, l), cB * kA * (m - j))
        if not a and j: add((a, j, l), (1, j - 1, l), cB * kB * j)
        if a and l < z: add((a, j, l), (0, j, l + 1), cw * kA * (z - l))
        if not a and l: add((a, j, l), (1, j, l - 1), cw * l)
    N, P, best = np.array([sum(s) for s in S], float), np.zeros(len(S)), (9, 0)
    P[ix[1, m, z]] = 1
    w1 = -(N @ L); w2 = -(w1 @ L); U = expm(L * 1e-2)
    for q in range(240):
        n = N @ P
        if n < 0.05: break
        best = min(best, (n * (w2 @ P) / (w1 @ P)**2, n)); P = U @ P
        if q % 10 == 9: U = U @ U
    return best


CASES = [(1, 1, -14.0, -13.6, 7.1, 8.2), (1, 4, -14.0, -13.2, 7.1, 10.0), (1, 12, -14.0, -12.7, 7.5, 10.0), (3, 30, -13.1, -11.7, 5.7, 10.0)]
# from a random search over kap_A, kap_B, c_AB and c_Aw between e^-14 and e^10; the last one was among 120 trials, so lower values may exist


def case(q):
    return q, gate(q[0], q[1], *np.exp(q[2:]))


# ---- 3. low coverage, any network ---------------------------------------------------------------------------------------------------------------
def network(seed):
    """Smallest s - 1 for a random network of 2 to 7 sites: start in equilibrium, just after a short dose from the gas, after a long one, and, as a
    control, with all molecules on the strongest site."""
    rng = np.random.default_rng(seed)
    M = rng.integers(2, 8)
    pi = np.exp(rng.uniform(-6, 0, M))                                                      # equilibrium occupancies
    a = np.exp(rng.uniform(-2, 0, M))                                                       # sticking on each site
    kap = a / pi; kap /= kap.max()                                                          # detailed balance with the gas
    c = np.triu(np.exp(rng.uniform(-6, 4, (M, M))) * (rng.random((M, M)) < 0.6), 1); c += c.T
    h = c / pi[None, :] * pi.min()                                                          # h[i, j]: hop from j to i
    A = np.diag(kap + h.sum(0)) - h
    dosed = kap * pi
    long = np.linalg.solve(A, dosed - expm(-A * rng.exponential(5)) @ dosed)
    out = []
    for N0 in (pi, dosed, long, np.eye(M)[np.argmax(pi)]):
        w = 9.0
        for t in np.append(0, np.geomspace(1e-3, 300, 40)):
            N = expm(-A * t) @ N0
            n, r, q = N.sum(), (A @ N).sum(), (A @ (A @ N)).sum()
            if n > 1e-6 * N0.sum():
                w = min(w, n * q / r**2 - 1)
        out.append(w)
    return out


if __name__ == "__main__":
    with Pool() as pool:
        R = pool.map(one, range(240), chunksize=5)
        print("1. exchange with every site: 240 random sets of 2 to 6 site energies; smallest s - 1")
        for key in R[0]:
            v = np.array([r[key] for r in R]) - 1
            print(f"   {key[0]:5s} {key[1]:18s} along one curve {np.nanmin(v[:, 0]):10.1e}   between doses {np.nanmin(v[:, 1]) if key[1] != 'strongest first' else np.nan:10.1e}"
                  f"   (sets with s < 1 - 1e-5: {np.sum(v[:, 0] < -1e-5)}; computed: {np.sum(np.isfinite(v[:, 0]))})")
        H = np.array(pool.map(heating, range(240), chunksize=5))
        print(f"   linear heating at 0.1 to 10 K/s, between doses, smallest s - 1: prepared in equilibrium at 100 to 250 K {H[:, 0].min():.1e}; filled at random {H[:, 1].min():.1e}")
        print("   one step of the proof, 20000 random pairs of layers, smallest growth of the ratio of the survival functions: %.1e (control, rate that rises with the age: %.1e)" % tuple(age_step()))
        print(f"   activated adsorption, along one curve, smallest s - 1: {min(pool.map(activated, range(400), chunksize=5)):.1e}")
        print("\n2. hops between neighbors only")
        three_sites()
        three_sites_doses()
        print("site A linked to z weak sites and to m sites B, which are linked to A only; parameters found by search")
        for (m, z, *x), (s, n) in pool.imap(case, CASES):
            print(f"   m = {m}  z = {z:2d}   s = {s:.3f} with {n:.2f} molecules left   ln kap_A, ln kap_B, ln c_AB, ln c_Aw = {x}")
        W = np.array(pool.map(network, range(1000), chunksize=20)).min(0)
        print("\n3. low coverage: 1000 random networks of 2 to 7 sites with detailed balance and site-dependent sticking; smallest s - 1")
        print("   in equilibrium %.1e   short dose from the gas %.1e   dose of finite time %.1e   all on the strongest site (control) %.1e" % tuple(W))
