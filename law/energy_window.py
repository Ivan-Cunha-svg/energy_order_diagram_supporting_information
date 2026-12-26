"""Section S7: what an isothermal experiment can see. Barrier of the sites that empty at the time t, R T ln(nu t); residence time on one
site; and time to empty a crystal or a pellet by diffusion with local equilibrium. Usage: python3 energy_window.py   (seconds)"""
import numpy as np
R = 8.314462e-3
print("1) R T ln(nu t), kJ/mol, for nu = 1e13 (1e15) 1/s")
for T in (40, 100, 200, 300, 400, 600):
    print(f"  T = {T} K  " + "  ".join(f"t = {lab}: {R*T*np.log(1e13*t):6.1f} ({R*T*np.log(1e15*t):6.1f})" for lab, t in (("1 s", 1), ("1 h", 3600), ("1 day", 86400))))
print("2) residence time at 300 K, nu = 1e13 1/s:", "  ".join(f"{E} kJ/mol: {1e-13*np.exp(E/(R*300)):.2g} s" for E in (30, 45, 60, 75, 95)))
print("3) mean time to empty a sphere, a^2/(15 D)")
print(f"  crystal, a = 1 um, D = 1e-14 m2/s: {1e-12/(15*1e-14):.1f} s")
ep, Dp, K = .35, 2e-6, 1e4; Dap = ep * Dp / (ep + (1 - ep) * K)
print(f"  pellet, a = 1 mm, macropore diffusivity 2e-6 m2/s, porosity 0.35, retention factor 1e4: D_ap = {Dap:.2g} m2/s, {1e-6/(15*Dap):.0f} s")
j = np.arange(1, 200001); print("  check of 1/15 with the series: 6/pi^4 sum j^-4 =", round(6 / np.pi**4 * (1 / j**4.).sum(), 6), "= 1/15 =", round(1 / 15, 6))
