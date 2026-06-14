# -*- coding: utf-8 -*-
"""
Block typology figure (two panels) for Sustainable Cities and Society (Elsevier).

(a) Block Typology Classification map
(b) Environmental Outcomes by Typology (mean Heat / O3 / CEI anomalies, +/- SE)

SCS / Elsevier artwork spec:
  - double-column width 190 mm (7.48 in); fonts >= 7 pt at final size; Times New Roman.
  - axis/border line weight 0.75 pt; exported at 600 dpi (PNG) + TIFF.
"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---- paths (run from the workspace root) ----
BASE = os.environ.get('NANNING_BASE', r'E:\南宁市街区尺度绿色悖论')
GRID_SHP = os.path.join(BASE, 'data', 'grid', 'nanning_grid_1km.shp')
ENV_CSV = os.path.join(BASE, 'data', 'panel', 'nanning_grid_corrected_o3_cei.csv')
TYPO_CSV = os.path.join(BASE, 'data', 'panel', 'nanning_grid_typology.csv')
OUT_DIR = os.path.join(BASE, 'data', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# ---- global style: Times New Roman, SCS font sizes ----
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 0.75,
    'font.size': 8,
    'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 8,
    'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
})

# ---- typology definition (codes 1-4) ----
TYPE_INFO = {
    1: ('#2ca02c', 'I: Open Ventilated'),
    2: ('#1f77b4', 'II: Ventilated Dense'),
    3: ('#ff7f0e', 'III: Blocked Sparse'),
    4: ('#d62728', 'IV: Compact Urban Core'),
}

# ---- load data ----
grid = gpd.read_file(GRID_SHP)
typo = pd.read_csv(TYPO_CSV)
env = pd.read_csv(ENV_CSV)
grid = grid.merge(typo, on='grid_id', how='left')
df = env.merge(typo, on='grid_id', how='inner')

# ---- figure: double column, two panels ----
FIG_W_IN = 190 / 25.4  # 190 mm
fig = plt.figure(figsize=(FIG_W_IN, 3.7))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.22,
                      left=0.06, right=0.985, top=0.92, bottom=0.12)

# ============================ (a) typology map ============================
axa = fig.add_subplot(gs[0, 0])
for code, (color, _) in TYPE_INFO.items():
    sub = grid[grid['typology'] == code]
    if len(sub):
        sub.plot(ax=axa, color=color, alpha=0.85, edgecolor='none')
grid.dissolve().boundary.plot(ax=axa, color='black', linewidth=0.6)

axa.set_xlabel('Longitude')
axa.set_ylabel('Latitude')
axa.set_title('(a) Block Typology Classification', fontweight='bold')
axa.set_aspect('equal')
axa.tick_params(width=0.75)

legend_patches = [Patch(facecolor=c, label=l, alpha=0.85) for c, l in TYPE_INFO.values()]
axa.legend(handles=legend_patches, loc='lower left', framealpha=0,
           handlelength=1.4, handleheight=0.9, borderpad=0.3, labelspacing=0.35)

# ============================ (b) environmental outcomes ============================
axb = fig.add_subplot(gs[0, 1])
order = [1, 2, 3, 4]
xticklab = ['I\nOpen\nVentilated', 'II\nVentilated\nDense',
            'III\nBlocked\nSparse', 'IV\nCompact\nUrban']
series = [('heat_anom', 'Heat Anomaly', '#e8665e'),
          ('o3_anom', r'O$_3$ Anomaly', '#4c93cf'),
          ('CEI', 'CEI', '#a06cb5')]

x = np.arange(len(order))
bw = 0.26
for j, (col, label, color) in enumerate(series):
    means = [df.loc[df['typology'] == t, col].mean() for t in order]
    ses = [df.loc[df['typology'] == t, col].std(ddof=1)
           / np.sqrt(df['typology'].eq(t).sum()) for t in order]
    axb.bar(x + (j - 1) * bw, means, bw, color=color, label=label,
            yerr=ses, capsize=2, error_kw=dict(elinewidth=0.8, capthick=0.8))

axb.axhline(0, color='black', linewidth=0.75)
axb.set_ylabel('Mean Value')
axb.set_title('(b) Environmental Outcomes by Typology', fontweight='bold')
axb.set_xticks(x)
axb.set_xticklabels(xticklab)
axb.tick_params(width=0.75)
axb.grid(axis='y', alpha=0.3, linewidth=0.5)
axb.set_axisbelow(True)
axb.legend(frameon=False, loc='upper left', handlelength=1.4,
           handleheight=0.9, borderpad=0.2, labelspacing=0.3)

# ---- export ----
png = os.path.join(OUT_DIR, 'nanning_block_typology_ab_scs.png')
tif = os.path.join(OUT_DIR, 'nanning_block_typology_ab_scs.tif')
fig.savefig(png, dpi=600)
fig.savefig(tif, dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
print('saved', png)
print('saved', tif)
