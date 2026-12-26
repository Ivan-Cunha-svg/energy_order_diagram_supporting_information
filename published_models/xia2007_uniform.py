"""The kinetic law derived from the rate equation of Xia et al., Appl. Surf. Sci. 253, 5851 (2007).

Uniform distribution of width d, edge Em, layer in internal equilibrium (their eqs. 5 and 8, desorption part,
E = desorption energy):
    r = A K (1 - Q),   K = exp(-Em/RT) [exp(Qd/RT) - 1] / [1 - exp(-(1-Q)d/RT)]
Differentiating (derived here; not in their article):
    E_r + RT s = Em + RT [ (d/RT)/(exp((1-Q)d/RT) - 1) - Q/(1-Q) ]
Part 1 compares this expression with numerical derivatives of ln r. Part 2 repeats it with the rate of Rudzinski and
Panczyk, J. Phys. Chem. B 104, 9149 (2000). Part 3 shows the effect of an adsorbed residue that is not counted in the
coverage. Energies in kJ/mol.
Usage: python3 xia2007_uniform.py
"""
from mpmath import mp, mpf, exp, log, diff, expm1

mp.dps = 30
R, EM, T = mpf("0.00831446262"), mpf(100), mpf(300)


def ln_r(q, temp, d):
    rt = R * temp
    return (log(1 - q) - EM / rt + log(expm1(q * d / rt))
            - log(-expm1(-(1 - q) * d / rt)))


print("   d      Q       s      E_r   E_r+RTs-Em  formula")
for d in map(mpf, ("5", "20", "40")):
    for q in map(mpf, ("0.003", "0.03", "0.1", "0.3", "0.6")):
        s = q * diff(lambda x: ln_r(x, T, d), q)
        er = -R * diff(lambda b: ln_r(q, 1 / b, d), 1 / T)
        rt = R * T
        f = rt * ((d / rt) / expm1((1 - q) * d / rt) - q / (1 - q))
        print("%5.0f %6.3f %7.3f %8.3f %10.4f %9.4f"
              % (d, q, s, er, er + rt * s - EM, f))

# --- Rudzinski and Panczyk, J. Phys. Chem. B 104, 9149 (2000) -----------------
# exp(-eps_c/RT) of their eq. 70 is the K of Xia. The rate (eqs. 49 and 68) differs:
# desorption part proportional to RT chi_c(eps_c) exp(-eps_c/RT).


def eps_c(q, temp, em, el):
    rt = R * temp
    x = (em - el) * q / rt
    return -rt * log((exp(x) - 1) / (exp(em / rt) - exp(x + el / rt)))


def ln_r_srt(q, temp, em, el):
    rt = R * temp
    c = eps_c(q, temp, em, el)
    occ = lambda e: 1 / (1 + exp((c - e) / rt))
    return log(rt * (occ(em) - occ(el)) / (em - el)) - c / rt


print("\nRudzinski-Panczyk, sites from 60 to 100 kJ/mol, 300 K (RT = %.3f)" % (R * T))
print("   Q   K(eq.70)/K(Xia)     s      E_r   E_r+RTs-Em")
el, d = mpf(60), mpf(40)
for q in map(mpf, ("0.01", "0.03", "0.1", "0.3", "0.6")):
    k_xia = exp(ln_r(q, T, d)) / (1 - q)
    s = q * diff(lambda x: ln_r_srt(x, T, EM, el), q)
    er = -R * diff(lambda b: ln_r_srt(q, 1 / b, EM, el), 1 / T)
    print("%5.2f %12.6f %11.3f %8.3f %9.3f"
          % (q, exp(-eps_c(q, T, EM, el) / (R * T)) / k_xia, s, er, er + R * T * s - EM))

# --- Adsorbed residue left out of the coverage -----------------------------
# If the measured coverage is n - n0, the apparent order is s (1 - n0/n); E_r does not change.
print("\nResidue n0 = 0.02 not counted (Xia, d = 40)")
print("   n      s   apparent s")
n0 = mpf("0.02")
for q in map(mpf, ("0.03", "0.05", "0.1", "0.2")):
    s = q * diff(lambda x: ln_r(x, T, d), q)
    ap = (q - n0) * diff(lambda x: ln_r(x + n0, T, d), q - n0)
    print("%5.2f %6.2f %8.2f" % (q, s, ap))
