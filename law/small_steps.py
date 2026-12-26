"""Section S8: small steps of pressure hide the mechanism. Exact master equation of a ring of six equal sites with attraction w between
neighbors (64 states), adsorption at the rate a on empty sites, desorption with exp(-j w/RT) for j occupied neighbors, hops at a rate h.
Detailed balance holds, so the response to a small step is a sum of exponentials with positive weights whatever the mechanism, and its
logarithmic rate cannot increase. Desorption into vacuum of the same system gives s < 1. Usage: python3 small_steps.py   (seconds)"""
import numpy as np
from scipy.linalg import expm
M = 6; S = 2**M; occ = np.array([[(s >> i) & 1 for i in range(M)] for s in range(S)]); theta = occ.mean(1)

def generator(a, w, h=0.):
    """Q[j, i]: rate from the state i to the state j; desorption constant of an isolated molecule = 1."""
    Q = np.zeros((S, S))
    for s in range(S):
        for i in range(M):
            l, r = (i - 1) % M, (i + 1) % M; j = occ[s, l] + occ[s, r]
            if occ[s, i]:
                Q[s ^ (1 << i), s] += np.exp(-j * w)
                for q in (l, r):                                                       # hop over a saddle of fixed height
                    if not occ[s, q]: Q[s ^ (1 << i) ^ (1 << q), s] += h * np.exp(-j * w)
            else: Q[s | (1 << i), s] += a
    return Q - np.diag(Q.sum(0))

def equilibrium(a, w):
    p = np.array([a**o.sum() * np.exp(w * sum(o[i] * o[(i + 1) % M] for i in range(M))) for o in occ]); return p / p.sum()

print("1) small step: weights of the exponentials in the approach of the coverage to equilibrium")
for w, h in ((0, 0), (1.5, 0), (1.5, 5), (-1.5, 0)):
    a = np.exp(-w); p = equilibrium(a, w); Q = generator(a, w, h); d = np.sqrt(p); A = Q * d[None, :] / d[:, None]                         # symmetric if detailed balance holds
    lam, V = np.linalg.eigh((A + A.T) / 2); c = V.T @ (d * (theta - p @ theta)); W = c**2; u = W > 1e-14 * W.max()
    t = np.linspace(0, 6, 400); f = (W[u, None] * -lam[u, None] * np.exp(lam[u, None] * t)).sum(0); q = -np.gradient(np.log(f), t)
    print(f"  w = {w:4.1f} RT, hops {h}: asymmetry {abs(A - A.T).max():.1e}, coverage {p @ theta:.2f}, exponentials with weight {u.sum()}, smallest weight {W[u].min():.1e} (all > 0), "
          f"logarithmic rate from {q[1]:.3f} to {q[-2]:.3f}, largest increase {max(np.diff(q[1:-1]).max(), 0):.1e}")
print("2) direct check of the weights: relative change of the coverage after a step of 0.1 % in a, by matrix exponential")
w = 1.5; a = np.exp(-w); p0, p1 = equilibrium(a / 1.001, w), equilibrium(a, w); Q = generator(a, w); d = np.sqrt(p1); lam, V = np.linalg.eigh(Q * d[None, :] / d[:, None]); W = (V.T @ (d * (theta - p1 @ theta)))**2
for t in (.3, 1, 3): print(f"  t = {t}: {theta @ (expm(Q * t) @ p0 - p1) / (theta @ (p0 - p1)):.5f}  sum of exponentials {(W * np.exp(lam * t)).sum() / W.sum():.5f}")
print("3) the same ring emptied into vacuum from the full layer: local order s at n = 0.8, 0.5, 0.2")
for w, h in ((0, 0), (1.5, 0), (1.5, 5)):
    Q = generator(0, w, h); p = np.zeros(S); p[-1] = 1; t = np.geomspace(1e-3, 200, 1500); lam, V = np.linalg.eig(Q); c = np.linalg.solve(V, p); P = (V @ (c[:, None] * np.exp(np.outer(lam, t)))).real
    n, r = theta @ P, -theta @ (Q @ P); s = np.gradient(np.log(r), np.log(n)); print(f"  w = {w} RT, hops {h}:", [round(float(np.interp(-x, -n, s)), 2) for x in (.8, .5, .2)])
