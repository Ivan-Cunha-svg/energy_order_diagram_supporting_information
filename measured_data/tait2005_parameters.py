"""Local order of n-alkanes on MgO(100) from the published parameters of Tait et al., J. Chem. Phys. 122, 164708 (2005).

E = E0 + g th + Edef exp(-th/thdef) (their Table II) and constant prefactor (their Table IV): s = 1 - (dE/dln th)/RT,
at the temperature where the 0.6 K/s curve passes through th with r = 0.05 ML/s. It is as good as the published
inversion: the layer is treated as a function of (theta, T) alone and the prefactor does not change with theta.
Usage: python3 tait2005_parameters.py
"""
import numpy as np
R = 8.314462e-3
P = {"methane": (11.1, 1.53, 7.53, .124, 13.1), "ethane": (21.3, 1.46, 7.72, .126, 14.9), "propane": (28.0, 1.40, 7.34, .146, 15.6),
     "butane": (34.5, .566, 8.37, .101, 15.7), "hexane": (46.0, .843, 11.1, .0972, 16.0), "octane": (62.9, .206, 12.9, .0745, 17.9),
     "decane": (77.6, .587, 15.7, .0679, 19.1)}
TH = (.05, .1, .2, .3, .5, .7)
print("theta  " + "".join(f"{t:8.2f}" for t in TH))
for m, (E0, g, Ed, td, ln) in P.items():
    o = []
    for t in TH:
        E = E0 + g * t + Ed * np.exp(-t / td); T = E / (R * (ln * np.log(10) + np.log(t / .05)))
        o.append(1 - (g * t - Ed * t / td * np.exp(-t / td)) / (R * T))
    print(f"{m:8s}" + "".join(f"{x:8.2f}" for x in o))
