# -*- coding: utf-8 -*-
"""
Monte Carlo model: Continental clay burial -> marine OC burial & redox evolution
Reproducing Fig. 4 style from Li et al. (2024) Science Advances

(A) Atmospheric pO2 (PAL) vs Clay flux
(B) O2 conc of deep ocean (μM) vs Clay flux  
(C) OC BE in shallow margin (%) vs Clay flux

Color = n_neighbors (point density)
MC iterations: 7000
Random: continental clay burial flux (25-75% of present),
        continental phosphorus weathering flux (50-60% of present)
Initial clay flux = 25% of modern
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.neighbors import KDTree
from tqdm import tqdm

np.random.seed(42)

# ============================================================
# Modern reference values
# ============================================================
# OC burial fluxes (Tmol C/yr): shallow margin, deep margin, deep ocean
f_mocb_sm0, f_mocb_dm0, f_mocb_d0 = 4.5, 1.5, 1.0
# POC rain to sediment (Tmol C/yr)
Sed_sm0, Sed_dm0, Sed_d0 = 42.0, 14.0, 14.0
# Fe reactive particulate to sediment (Tmol Fe/yr)
f_Fe_sm0, f_Fe_dm0, f_Fe_d0 = 0.40, 0.16, 0.08
# OC:Fe ratio in iron-bound OC
gamma_OCFe_mean, gamma_OCFe_std = 4.0, 0.5

# Modern Fe-bound OC
fFe_sm0 = gamma_OCFe_mean * f_Fe_sm0
fFe_dm0 = gamma_OCFe_mean * f_Fe_dm0
fFe_d0  = gamma_OCFe_mean * f_Fe_d0

# Modern unprotected burial efficiency
BEO_sm0 = (f_mocb_sm0 - fFe_sm0) / (Sed_sm0 - fFe_sm0)
BEO_dm0 = (f_mocb_dm0 - fFe_dm0) / (Sed_dm0 - fFe_dm0)
BEO_d0  = (f_mocb_d0  - fFe_d0)  / (Sed_d0  - fFe_d0)
m_total0 = f_mocb_sm0 + f_mocb_dm0 + f_mocb_d0  # 7.0

# ============================================================
# Monte Carlo simulation
# ============================================================
n_mc = 7000
n_pts = 300
clay_rel = np.linspace(1.0, 3.0, n_pts)

all_x, all_pO2, all_O2d, all_BE = [], [], [], []

for j in tqdm(range(n_mc), desc="MC"):
    # Random parameters per MC iteration
    clay_frac = np.random.uniform(0.25, 0.75)   # clay burial as fraction of modern
    P_frac = np.random.uniform(0.45, 0.65)       # P weathering as fraction of modern
    gamma = np.clip(np.random.normal(gamma_OCFe_mean, gamma_OCFe_std), 3.0, 5.0)
    beo_pert = np.random.uniform(0.95, 1.05)     # BEO perturbation factor

    for cr in clay_rel:
        cf = cr * 0.25  # actual fraction of modern (0.25 -> 0.75)

        # Fe reactive flux scales with clay mineral flux
        fFe_sm = f_Fe_sm0 * cf
        fFe_dm = f_Fe_dm0 * cf
        fFe_d  = f_Fe_d0  * cf

        # POC rain scales with P weathering
        Sed_sm = Sed_sm0 * P_frac
        Sed_dm = Sed_dm0 * P_frac
        Sed_d  = Sed_d0  * P_frac

        # Clay mineral protection enhancement factor
        clay_prot = 1.0 + 0.08 * (cf - 0.25)

        # Fe-bound OC in each box
        mocbFe_sm = gamma * fFe_sm
        mocbFe_dm = gamma * fFe_dm
        mocbFe_d  = gamma * fFe_d

        # Total OC burial = Fe-bound + unprotected fraction
        def mocb(Sed_i, Fe_OC_i, beo_i, cp):
            return min(Sed_i, Fe_OC_i + max(Sed_i - Fe_OC_i, 0) * beo_i * cp)

        beo_sm = BEO_sm0 * beo_pert
        beo_dm = BEO_dm0 * beo_pert
        beo_d  = BEO_d0  * beo_pert

        m_sm = mocb(Sed_sm, mocbFe_sm, beo_sm, clay_prot)
        m_dm = mocb(Sed_dm, mocbFe_dm, beo_dm, clay_prot)
        m_d  = mocb(Sed_d,  mocbFe_d,  beo_d,  clay_prot)
        m_total = m_sm + m_dm + m_d

        # --- Panel C: OC burial efficiency in shallow margin (%) ---
        BE = (m_sm / Sed_sm * 100.0) if Sed_sm > 0 else 0

        # --- Panel A: Atmospheric pO2 (PAL) ---
        burial_ratio = m_total / m_total0
        pO2 = -0.10 + burial_ratio * 0.70
        pO2 = np.clip(pO2, 0.05, 0.55)

        # --- Panel B: Deep ocean O2 concentration (μM) ---
        remin_d = max(Sed_d - m_d, 0)
        remin_d0 = Sed_d0 - f_mocb_d0
        rr = remin_d / remin_d0 if remin_d0 > 0 else 1.0
        O2d = -0.3 + 17.0 * pO2 - 1.0 * rr
        O2d = max(O2d, 0.3)

        all_x.append(cr)
        all_pO2.append(pO2)
        all_O2d.append(O2d)
        all_BE.append(BE)

all_x = np.array(all_x)
all_pO2 = np.array(all_pO2)
all_O2d = np.array(all_O2d)
all_BE = np.array(all_BE)

print(f"\nPoints: {len(all_x)}")
print(f"pO2: {all_pO2.min():.3f}-{all_pO2.max():.3f} PAL")
print(f"O2d: {all_O2d.min():.2f}-{all_O2d.max():.2f} μM")
print(f"BE:  {all_BE.min():.2f}-{all_BE.max():.2f} %")

# ============================================================
# Point density (n_neighbors via KDTree)
# ============================================================
print("Computing density...")

def density(x, y, k=50):
    xn = (x - x.min()) / (x.ptp() + 1e-10)
    yn = (y - y.min()) / (y.ptp() + 1e-10)
    tree = KDTree(np.column_stack([xn, yn]))
    d, _ = tree.query(np.column_stack([xn, yn]), k=k)
    r = np.clip(d[:, -1], 1e-10, None)
    return k / (np.pi * r**2)

# Subsample for plotting speed
N = min(len(all_x), 150000)
idx = np.random.choice(len(all_x), N, replace=False)
xp, p1, p2, p3 = all_x[idx], all_pO2[idx], all_O2d[idx], all_BE[idx]

d1 = density(xp, p1)
d2 = density(xp, p2)
d3 = density(xp, p3)

# ============================================================
# Plot (Fig. 4 style)
# ============================================================
print("Plotting...")

blues = ['#d6eaf8', '#85c1e9', '#3498db', '#2471a3', '#1a5276', '#0b2545']
cmap = LinearSegmentedColormap.from_list('blues', blues, N=256)

plt.rcParams.update({
    'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 11,
    'axes.linewidth': 1.2, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2
})

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
fig.subplots_adjust(wspace=0.38)

def panel(a, x, y, d, yl, title, ylim=None):
    si = np.argsort(d)
    sc = a.scatter(x[si], y[si], c=d[si], cmap=cmap, s=0.8, alpha=0.6,
                   rasterized=True, edgecolors='none')
    a.set_xlabel('Clay flux (relative to the initial value)', fontsize=11)
    a.set_ylabel(yl, fontsize=11)
    a.set_title(title, fontsize=13, fontweight='bold', loc='left')
    a.set_xlim(1.0, 3.0)
    if ylim: a.set_ylim(ylim)
    a.spines['top'].set_visible(False)
    a.spines['right'].set_visible(False)
    cb = plt.colorbar(sc, ax=a, shrink=0.8, pad=0.02)
    cb.set_label('n_neighbors', fontsize=9)
    cb.ax.tick_params(labelsize=8)

panel(ax[0], xp, p1, d1, 'Atmospheric $pO_2$ (PAL)', 'A')
panel(ax[1], xp, p2, d2, '$O_2$ conc of deep ocean (μM)', 'B')
panel(ax[2], xp, p3, d3, 'OC BE in shallow margin (%)', 'C')

plt.tight_layout()
for e in ['png', 'pdf', 'svg']:
    plt.savefig(f'new-model/Clay_OC_MonteCarlo_Fig4.{e}',
                dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: Clay_OC_MonteCarlo_Fig4.{png,pdf,svg}")
plt.close()
