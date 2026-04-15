"""
Question 2 — Optimisation du design de l'accéléromètre MEMS
============================================================
Maximise la sensibilité dC/da sous la contrainte :

    a_max = d0 * k / (m * G)  >=  50 g

Paramètres libres dans leurs plages typiques ADXL345.
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize
import matplotlib.pyplot as plt
from condensateur_interdigite import interdigitated_capacitance

"""Constantes physiques et plages de paramètres."""
EPS0    = 8.854e-12
G       = 9.81
A_CIBLE = 50   # g

BOUNDS = {
    'k':  (0.1,    10.0),      # N/m
    'm':  (0.1e-9, 1e-9),      # kg
    'd0': (1e-6,   20e-6),     # m
    'N':  (1,      100),       # paires
    'l':  (10e-6,  500e-6),    # m
    'e':  (1e-6,   5e-6),      # m
}

# Fonctions analytiques
def sensitivity_ana(k, m, d0, N, l, e, a_g=0):
    """dC/da [F/g] — équation (7) du rapport."""
    A = e * l * N
    denom = k * d0 - m * a_g * G
    if np.any(denom <= 0):
        return 0.0
    return EPS0 * A * m * G * k / denom**2

def a_max_g(d0, k, m):
    return d0 * k / (m * G)

def capacitance_ana(k, m, d0, N, l, e, a_g):
    A = e * l * N
    return EPS0 * A / (d0 - m * a_g * G / k)


# Design Q1 (référence)
k_Q1=0.1; m_Q1=1e-9; d0_Q1=1e-6; N_Q1=100; l_Q1=500e-6; e_Q1=5e-6
sens_Q1 = sensitivity_ana(k_Q1, m_Q1, d0_Q1, N_Q1, l_Q1, e_Q1) * 1e15
amax_Q1 = a_max_g(d0_Q1, k_Q1, m_Q1)


# Optimisation — évolution différentielle + polish SLSQP
# Étape 1 — exploration globale (avec pénalité pour guider la recherche)
bounds_list = [BOUNDS['k'], BOUNDS['m'], BOUNDS['d0'],
               BOUNDS['N'], BOUNDS['l'], BOUNDS['e']]

def objective_penalite(x):
    k, m, d0, N_r, l, e = x
    N = int(round(N_r))
    amax = a_max_g(d0, k, m)
    if amax < A_CIBLE:
        return 1e10 * (A_CIBLE - amax)**2
    return -sensitivity_ana(k, m, d0, N, l, e)

result = differential_evolution(
    objective_penalite, bounds_list,
    seed=42, maxiter=2000, tol=1e-12,
    popsize=25, polish=False, disp=False
)

# Étape 2 — polish SLSQP avec contrainte explicite
# IMPORTANT : fonction objectif SANS pénalité cette fois
def objective_pur(x):
    k, m, d0, N_r, l, e = x
    N = int(round(N_r))
    return -sensitivity_ana(k, m, d0, N, l, e)  # ← pas de pénalité

constraints = [{
    'type': 'ineq',
    'fun': lambda x: a_max_g(x[2], x[0], x[1]) - A_CIBLE  # ≥ 0
}]

result_polish = minimize(
    objective_pur,          # ← fonction pure sans pénalité
    x0=result.x,
    bounds=bounds_list,
    constraints=constraints,
    method='SLSQP',
    options={'ftol': 1e-15, 'maxiter': 10000}
)

k_opt, m_opt, d0_opt, N_r, l_opt, e_opt = result_polish.x
N_opt  = int(round(N_r))
sens_opt = sensitivity_ana(k_opt, m_opt, d0_opt, N_opt, l_opt, e_opt) * 1e15
amax_opt = a_max_g(d0_opt, k_opt, m_opt)

print(f"  a_max = {amax_opt:.6f} g")  # 6 décimales pour voir la vraie valeur
print(f"  Contrainte respectée : {amax_opt >= A_CIBLE}")  # True ou False
print(f"  Succès : {result.success}")
print(f"  k   = {k_opt:.5f} N/m        plage [{BOUNDS['k'][0]:.1f}, {BOUNDS['k'][1]:.1f}]")
print(f"  m   = {m_opt*1e9:.5f} µg      plage [{BOUNDS['m'][0]*1e9:.1f}, {BOUNDS['m'][1]*1e9:.1f}]")
print(f"  d0  = {d0_opt*1e6:.5f} µm     plage [{BOUNDS['d0'][0]*1e6:.1f}, {BOUNDS['d0'][1]*1e6:.1f}]")
print(f"  N   = {N_opt:d} paires       plage [{int(BOUNDS['N'][0])}, {int(BOUNDS['N'][1])}]")
print(f"  l   = {l_opt*1e6:.2f} µm      plage [{BOUNDS['l'][0]*1e6:.0f}, {BOUNDS['l'][1]*1e6:.0f}]")
print(f"  e   = {e_opt*1e6:.5f} µm     plage [{BOUNDS['e'][0]*1e6:.1f}, {BOUNDS['e'][1]*1e6:.1f}]")
print(f"\n  a_max = {amax_opt:.2f} g  {'✓' if amax_opt >= A_CIBLE else '✗'}")
print(f"  dC/da = {sens_opt:.4f} fF/g")
print(f"\n  → L'optimiseur sature la contrainte (a_max = {A_CIBLE} g exactement)")
print(f"    et pousse N, l, e à leur maximum car ils n'affectent pas a_max.")
print(f"    La contrainte force : k = A_CIBLE·G·m / d0")
print(f"    Valeur attendue analytiquement : k = {A_CIBLE*G*m_opt/d0_opt:.5f} N/m")


# Résumé comparatif
print("\n" + "=" * 57)
print("RÉSUMÉ COMPARATIF")
print("=" * 57)
print(f"  {'Paramètre':<22} {'Design Q1':>12} {'Optimisé':>12}")
print(f"  {'-'*46}")
print(f"  {'k (N/m)':<22} {k_Q1:>12.4f} {k_opt:>12.4f}")
print(f"  {'m (µg)':<22} {m_Q1*1e9:>12.4f} {m_opt*1e9:>12.4f}")
print(f"  {'d0 (µm)':<22} {d0_Q1*1e6:>12.4f} {d0_opt*1e6:>12.4f}")
print(f"  {'N (paires)':<22} {N_Q1:>12d} {N_opt:>12d}")
print(f"  {'l (µm)':<22} {l_Q1*1e6:>12.2f} {l_opt*1e6:>12.2f}")
print(f"  {'e (µm)':<22} {e_Q1*1e6:>12.4f} {e_opt*1e6:>12.4f}")
print(f"  {'-'*46}")
print(f"  {'a_max (g)':<22} {amax_Q1:>12.2f} {amax_opt:>12.2f}")
print(f"  {'dC/da (fF/g)':<22} {sens_Q1:>12.4f} {sens_opt:>12.4f}")
print(f"  {'Gain vs Q1':<22} {'1.00×':>12} {sens_opt/sens_Q1:>11.4f}×")


# Simulation numérique du design optimisé
print("\n" + "=" * 57)
print("SIMULATION NUMÉRIQUE (grille 2D)")
print("=" * 57)

gap_px = 4
scale  = gap_px / d0_opt
t_px   = max(2, int(round(e_opt * scale)))
l_px   = 60
N_sim  = min(4, N_opt)
S_sim  = N_sim * (t_px + gap_px) + 10

print(f"  gap={gap_px} px, t={t_px} px, l={l_px} px, N_sim={N_sim}, S={S_sim}")

C_num    = interdigitated_capacitance(S_sim, N_sim, l_px, t_px, gap=gap_px)
C_SI     = C_num * EPS0 / scale
l_sim_m  = l_px / scale
C_extrap = C_SI * (N_opt / N_sim) * (l_opt / l_sim_m)

print(f"  C grille     = {C_num:.4f} (unités ε₀·px)")
print(f"  C extrapolée = {C_extrap*1e15:.4f} fF  (N={N_opt}, l={l_opt*1e6:.0f} µm)")


# Graphiques
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# — 1. Sensibilité vs k (les autres paramètres = optimisés) —
k_range  = np.linspace(BOUNDS['k'][0], BOUNDS['k'][1], 300)
amax_arr = a_max_g(d0_opt, k_range, m_opt)
sens_arr = sensitivity_ana(k_range, m_opt, d0_opt, N_opt, l_opt, e_opt) * 1e15
valid    = amax_arr >= A_CIBLE

ax = axes[0, 0]
ax.plot(k_range[~valid], sens_arr[~valid], 'gray', lw=1.5, alpha=0.4,
        label="Non admissible")
ax.plot(k_range[valid],  sens_arr[valid],  'r-', lw=2,
        label="Admissible (a_max ≥ 50 g)")
ax.axvline(k_opt, color='k', ls='--', lw=1.2, label=f"k optimal = {k_opt:.4f}")
ax.set_xlabel("k (N/m)"); ax.set_ylabel("dC/da (fF/g)")
ax.set_title("Sensibilité en fonction de la constante de rappel (k) \n(autres paramètres optimisés)")
ax.legend(fontsize=8); ax.grid(alpha=0.4)

# — 2. Sensibilité vs d0 —
d0_range  = np.linspace(BOUNDS['d0'][0], BOUNDS['d0'][1], 300)
amax_d0   = a_max_g(d0_range, k_opt, m_opt)
# recalcul de k à chaque d0 pour saturer exactement la contrainte
k_d0      = A_CIBLE * G * m_opt / d0_range
sens_d0   = sensitivity_ana(k_d0, m_opt, d0_range, N_opt, l_opt, e_opt) * 1e15

ax2 = axes[0, 1]
ax2.set_xlim(1, 4)
ax2.set_ylim(10, 45)
ax2.semilogy(d0_range*1e6, sens_d0, 'b-', lw=2,
             label="k = k_min(d0)  [contrainte saturée]")
ax2.axvline(d0_opt*1e6, color='k', ls='--', lw=1.2,
            label=f"d0 optimal = {d0_opt*1e6:.2f} µm")
ax2.set_xlabel("Distance entre les plaques (µm)"); ax2.set_ylabel("Sensibilité dC/da (fF/g)")
ax2.set_title("Sensibilité en fonction de la distance entre les plaques\n(k ajusté pour a max = 50 g)")
ax2.legend(fontsize=8); ax2.grid(True, which='both', alpha=0.4)

# — 3. Sensibilité vs m (k ajusté) —
m_range = np.linspace(BOUNDS['m'][0], BOUNDS['m'][1], 300)
k_m     = A_CIBLE * G * m_range / d0_opt
sens_m  = sensitivity_ana(k_m, m_range, d0_opt, N_opt, l_opt, e_opt) * 1e15
ax3 = axes[1, 0]
ax3.set_ylim(43, 45)
ax3.plot(m_range*1e9, sens_m, 'g-', lw=2,
         label="k = k_min(m)  [contrainte saturée]")
ax3.axvline(m_opt*1e9, color='k', ls='--', lw=1.2,
            label=f"m optimal = {m_opt*1e9:.4f} µg")
ax3.set_xlabel("Masse (µg)"); ax3.set_ylabel("Sensibilité dC/da (fF/g)")
ax3.set_title("Sensibilité en fonction de la masse\n(k ajusté pour a_max = 50 g)")
ax3.legend(fontsize=8); ax3.grid(alpha=0.4)

# — 4. C(a) Q1 vs optimisé —
a_plot = np.linspace(0, A_CIBLE * 0.95, 300)
C_Q1_p  = capacitance_ana(k_Q1, m_Q1, d0_Q1, N_Q1, l_Q1, e_Q1, a_plot)*1e15
C_opt_p = capacitance_ana(k_opt, m_opt, d0_opt, N_opt, l_opt, e_opt, a_plot)*1e15

ax4 = axes[1, 1]
ax4.plot(a_plot, C_Q1_p,  'b-',  lw=2,
         label=f"Q1  (a_max={amax_Q1:.1f} g,  dC/da={sens_Q1:.1f} fF/g)")
ax4.plot(a_plot, C_opt_p, 'r--', lw=2,
         label=f"Opt (a_max={amax_opt:.0f} g, dC/da={sens_opt:.1f} fF/g)")
ax4.set_xlabel("Accélération (g)"); ax4.set_ylabel("C (fF)  [modèle plaque parallèle]")
ax4.set_title("C(a) — Q1 vs design optimisé")
ax4.legend(fontsize=9); ax4.grid(alpha=0.4)

plt.suptitle(f"Optimisation MEMS — contrainte a_max ≥ {A_CIBLE} g", fontsize=13, y=1.01)
plt.tight_layout()
plt.show()
plt.close()
print("\nGraphiques sauvegardés.")