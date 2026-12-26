#!/usr/bin/env python3
"""Edge of a power-law distribution of site energies in two other kinetic observables, exact integrals.
(1) Isothermal desorption from independent sites, barrier E_d = E0 + alpha E (Bronsted-Evans-Polanyi), rate nu exp(-E_d/RT):
    remaining fraction N(t,T) = int exp(-nu t e^{-E_d/RT}) (-dG). With m_t = -dln N/dln t and the isoconversional activation
    energy E_iso = R dln t/d(1/T) at fixed N, the law checked is E_iso + k RT/m_t = E0 + alpha E_max.
(2) Linear (Henry) regime: the sojourn time of a visit to a site of energy E is exponential with mean e^{E/RT}/nu, and visits
    are proportional to abundance, so the n-th cumulant of the retention time is proportional to n! int e^{nE/RT} (-dG), the
    Henry integral at T/n. Checked: (kappa_3/3!)(kappa_1)/(kappa_2/2!)^2 = (4/3)^k and
    (1/n) dln kappa_n/d(1/RT) = E_max - k RT/n.
Usage: python3 isoconversional_edge.py
"""
import numpy as np
from scipy.optimize import brentq
R = 8.314462618e-3; T0 = 300.0; out = []
def edge(k, Emax, W, N=400001):
    E = np.linspace(Emax - W, Emax, N); g = (Emax - E)**(k - 1); return E, g/np.trapezoid(g, E)
out.append("(1) desorption: residual E_iso + k RT/m_t - (E0 + alpha E_max) (kJ/mol); m_t; N remaining")
for k, W, alpha in ((2, 150.0, 1.0), (2, 150.0, 0.6), (3, 150.0, 0.8), (1, 150.0, 1.0), (2, 22.0, 1.0), (2, 22.0, 0.6)):
    Emax, E0, lnnu = 50.0, 5.0, np.log(1e13); E, g = edge(k, Emax, W)
    def lnN(lnt, T): return np.log(np.trapezoid(np.exp(-np.exp(lnnu + lnt - (E0 + alpha*E)/(R*T)))*g, E))
    row = []
    for x in (8.0, 3.0, 0.0, -1.5):                      # x = (E0 + alpha E_max)/RT - ln(nu t): large = short times
        lnt = (E0 + alpha*Emax)/(R*T0) - lnnu - x; N0 = lnN(lnt, T0); h = 1e-3; dT = 0.3
        mt = -(lnN(lnt + h, T0) - lnN(lnt - h, T0))/(2*h)
        tp = brentq(lambda l: lnN(l, T0 + dT) - N0, lnt - 5, lnt + 5, xtol=1e-13); tm = brentq(lambda l: lnN(l, T0 - dT) - N0, lnt - 5, lnt + 5, xtol=1e-13)
        Eiso = R*(tp - tm)/(1/(T0 + dT) - 1/(T0 - dT))
        row.append(f"x={x:+.1f}: {Eiso + k*R*T0/mt - (E0 + alpha*Emax):+.1e} (m_t={mt:.3f}, N={np.exp(N0):.1e})")
    out.append(f"   k={k}, W={W:g}, alpha={alpha}: " + ";  ".join(row))
out.append("(2) cumulants in the linear regime: ratio (k3/6) k1/(k2/2)^2 against (4/3)^k; apparent energies (1/n) dln k_n/d(1/RT) against E_max - k RT/n")
for k, W in ((1, 20.0), (2, 22.0), (3, 25.0), (2, 80.0)):
    Emax = 50.0; E, g = edge(k, Emax, W)
    def lnmom(n, T): a = n*(E - Emax)/(R*T); return n*Emax/(R*T) + np.log(np.trapezoid(np.exp(a)*g, E))
    c = [lnmom(n, T0) for n in (1, 2, 3)]; ratio = np.exp(c[2] + c[0] - 2*c[1]); dT = 0.5
    en = [(lnmom(n, T0 + dT) - lnmom(n, T0 - dT))/(1/(R*(T0 + dT)) - 1/(R*(T0 - dT)))/n for n in (1, 2, 3)]
    out.append(f"   k={k}, W={W:g}: ratio {ratio:.4f} vs {(4/3)**k:.4f} (k from ratio {np.log(ratio)/np.log(4/3):.3f});  energies "
               + ", ".join(f"n={n}: {e:.3f} vs {Emax - k*R*T0/n:.3f}" for n, e in zip((1, 2, 3), en)))
print("\n".join(out))
