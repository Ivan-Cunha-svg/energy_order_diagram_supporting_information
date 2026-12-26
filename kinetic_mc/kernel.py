"""Rejection-free kinetic Monte Carlo of desorption from a lattice of unequal sites, with migration between them.

Square lattice, periodic, one molecule per site. Molecule on site i, with m occupied neighbours:
  depth       e_i = E_i + w m                        (w > 0: attraction between nearest neighbours)
  desorption  k_i = nu exp(-e_i/RT)
  migration   h k_i to each of the 4 neighbours if empty (or to 4 sites drawn from the whole lattice, topology "mixed")
All the saddles between sites lie at the same height, D below the gas, so 4h = H = H0 exp(D/RT), and the rates obey detailed
balance for any E_i and w. H is the number of hops tried per desorption event, for a molecule with empty surroundings.

Choice of events: the rates are sorted into classes of width 2 (upper bound 2^-c of the largest rate); a class is chosen by
its count, a molecule at random within it, accepted with probability rate/bound (> 1/2). Counts are integers and bounds powers of 2, so the total is exact.
Time advances by the mean waiting time. Results are binned in ln n: r = <S>, S = sum of k_i over the molecules, divided by the
number of sites, averaged over the time spent in the bin.
"""
import numpy as np
from numba import njit

R = 8.314462618e-3
NC = 64


@njit(cache=True)
def desorb(E, w, RT, H, mixed, occ, edges, seed):
    """Empties the layer occ (changed in place) down to exp(edges[0]) of the sites. E: site energies, L x L, flattened.
    Rates in units of nu exp(-Emax_eff/RT), Emax_eff = max(E) + 4 w. Returns time, integral of S dt, integral of ln n dt per bin."""
    np.random.seed(seed); N = E.size; L = int(np.sqrt(N) + .5); nb = np.empty((N, 4), np.int32)
    for i in range(N):
        y, x = divmod(i, L); nb[i, 0] = y * L + (x + 1) % L; nb[i, 1] = y * L + (x - 1) % L; nb[i, 2] = ((y + 1) % L) * L + x; nb[i, 3] = ((y - 1) % L) * L + x
    k = np.zeros((N, 5)); cl = np.zeros((N, 5), np.int32)            # rate and class of each site for m = 0..4 neighbours
    e0 = E.min() + 4 * min(w, 0.); kmax = np.exp((E.max() + 4 * max(w, 0.) - e0) / RT); top = 2. ** np.ceil(np.log2(kmax))
    for i in range(N):
        for m in range(5):
            q = np.exp(-(E[i] + w * m - e0) / RT); k[i, m] = q * kmax; cl[i, m] = min(NC - 1, int(np.log2(top / k[i, m])))
    bound = top * 2. ** -np.arange(NC); inter = w != 0.
    M = np.zeros(N, np.int32); cnt = np.zeros(NC, np.int64); mem = np.empty((NC, N), np.int32); pos = np.zeros(N, np.int32); S = 0.; n = 0
    if inter:
        for i in range(N):
            for j in nb[i]: M[i] += occ[j]
    for i in range(N):
        if occ[i]:
            c = cl[i, M[i]]; mem[c, cnt[c]] = i; pos[i] = cnt[c]; cnt[c] += 1; S += k[i, M[i]]; n += 1
    cmax = cl.max() + 1; nbin = edges.size - 1; t = np.zeros(nbin); A = np.zeros(nbin); B = np.zeros(nbin); hops = 0; lost = 0
    pd = 1 / (1 + H); b = nbin - 1; ln = np.log(n / N); stop = edges[0]; steps = 0; W = 0.
    for c in range(cmax): W += cnt[c] * bound[c]
    while ln > stop and n > 1:
        steps += 1
        if steps % 1000000 == 0:                                      # rounding of the running sums
            S = 0.
            for c in range(cmax):
                for a in range(cnt[c]): S += k[mem[c, a], M[mem[c, a]]]
        if ln <= edges[-1]:
            while ln < edges[b]: b -= 1
            t[b] += 1 / (W * (1 + H)); A[b] += S / (W * (1 + H)); B[b] += ln / (W * (1 + H))
        u = np.random.random() * W; c = 0
        while u >= cnt[c] * bound[c] and c < cmax - 1: u -= cnt[c] * bound[c]; c += 1
        if cnt[c] == 0: continue
        i = mem[c, int(np.random.random() * cnt[c])]
        if np.random.random() * bound[c] >= k[i, M[i]]: continue
        j = -1
        if np.random.random() >= pd:
            j = np.random.randint(N) if mixed else nb[i, np.random.randint(4)]
            if occ[j]: continue
            hops += 1
        # remove i
        c = cl[i, M[i]]; q = mem[c, cnt[c] - 1]; mem[c, pos[i]] = q; pos[q] = pos[i]; cnt[c] -= 1; W -= bound[c]; S -= k[i, M[i]]; occ[i] = 0
        if inter:
            for q in nb[i]:
                if occ[q]:
                    c = cl[q, M[q]]; z = mem[c, cnt[c] - 1]; mem[c, pos[q]] = z; pos[z] = pos[q]; cnt[c] -= 1; W -= bound[c]; S -= k[q, M[q]]
                    c = cl[q, M[q] - 1]; mem[c, cnt[c]] = q; pos[q] = cnt[c]; cnt[c] += 1; W += bound[c]; S += k[q, M[q] - 1]
                M[q] -= 1
        if j < 0: n -= 1; lost += 1; ln = np.log(n / N); continue
        occ[j] = 1; c = cl[j, M[j]]; mem[c, cnt[c]] = j; pos[j] = cnt[c]; cnt[c] += 1; W += bound[c]; S += k[j, M[j]]
        if inter:
            for q in nb[j]:
                if occ[q]:
                    c = cl[q, M[q]]; z = mem[c, cnt[c] - 1]; mem[c, pos[q]] = z; pos[z] = pos[q]; cnt[c] -= 1; W -= bound[c]; S -= k[q, M[q]]
                    c = cl[q, M[q] + 1]; mem[c, cnt[c]] = q; pos[q] = cnt[c]; cnt[c] += 1; W += bound[c]; S += k[q, M[q] + 1]
                M[q] += 1
    return t, A, B, hops, lost, steps


def energies(k, L, patch, rng, Emax=100., W=40.):
    """Site energies Emax - W x, density of x = k x^(k-1), one energy for each patch x patch block, laid at random.
    The energies are the quantiles of the distribution, so that every surface has the same list of energies."""
    m = (L // patch) ** 2; x = ((np.arange(m) + .5) / m) ** (1 / k)
    e = rng.permutation(Emax - W * x).reshape(L // patch, -1)
    return np.kron(e, np.ones((patch, patch))).ravel()


def run(E, T, H, edges, seed, w=0., mixed=False, occ=None, nu=1e13):
    """ln n and ln r (per second) at the bins of edges (in ln n), from the full layer unless occ is given; hops made per molecule lost"""
    E = np.asarray(E, float); occ = np.ones(E.size, np.int8) if occ is None else occ.astype(np.int8).copy()
    t, A, B, hops, lost, steps = desorb(E, w, R * T, H, mixed, occ, np.asarray(edges, float), seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        return B / t, np.log(A / t / E.size) + np.log(nu) - (E.max() + 4 * max(w, 0)) / (R * T), hops / max(lost, 1), steps
