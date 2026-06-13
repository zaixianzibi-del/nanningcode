# -*- coding: utf-8 -*-
"""
SHAP Feature Importance and Bee Swarm Plot
Three models (Heat Anomaly, O3 Anomaly, CEI) in three rows
A4 double-column layout, SCI journal style
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = f'{BASE}/data/figures'

# Load data
print('Loading data...')
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
clcd = pd.read_csv(f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv')

# Merge
panel = panel.merge(morph[['grid_id', 'vpi', 'bh_mean', 'bh_std', 'road_density', 'bcr_osm']], 
                    on='grid_id', how='left')
panel = panel.merge(clcd[['grid_id', 'frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']], 
                    on='grid_id', how='left')

# Fill NaN
for col in ['frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']:
    panel[col] = panel[col].fillna(0)

panel = panel.dropna(subset=['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean'])

# Aggregate to grid level
gm = panel.groupby('grid_id').agg(
    heat_anom=('heat_anom', 'mean'), o3_anom=('o3_anom', 'mean'), CEI=('CEI', 'mean'),
    ndvi=('ndvi', 'first'), vpi=('vpi', 'first'),
    bh_mean=('bh_mean', 'first'), bh_std=('bh_std', 'first'), bcr_osm=('bcr_osm', 'first'),
    frac_forest=('frac_forest', 'first'), frac_impervious=('frac_impervious', 'first'),
    frac_water=('frac_water', 'first'), road_density=('road_density', 'first'),
    shannon_diversity=('shannon_diversity', 'first'),
).reset_index()

feature_cols = ['ndvi', 'vpi', 'bh_mean', 'bh_std', 'bcr_osm',
                'frac_forest', 'frac_impervious', 'frac_water',
                'road_density', 'shannon_diversity']
feature_labels = ['NDVI', 'VPI', 'Building Height', 'Height Variation', 'BCR',
                  'Forest Fraction', 'Impervious Fraction', 'Water Fraction',
                  'Road Density', 'Shannon Diversity']

X = gm[feature_cols].values
targets = ['heat_anom', 'o3_anom', 'CEI']
target_labels = ['Heat Anomaly', r'O$_3$ Anomaly', 'CEI']

print(f'Grids: {len(gm)}, Features: {len(feature_cols)}')

# Create figure: 3 rows x 2 columns (A4 double-column, larger for readability)
fig, axes = plt.subplots(3, 2, figsize=(7.48, 10))

for row_idx, (target, target_label) in enumerate(zip(targets, target_labels)):
    print(f'Processing {target_label}...')
    y = gm[target].values
    
    # Train GBR model
    model = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, min_samples_leaf=10, random_state=42)
    model.fit(X, y)
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Left: Feature importance (mean |SHAP|)
    ax_left = axes[row_idx, 0]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_labels,
        'importance': mean_abs_shap,
        'idx': range(len(feature_labels))
    }).sort_values('importance', ascending=True)
    
    # Multi-color scheme: different colors for each row
    if row_idx == 0:  # Heat Anomaly - Red/Orange
        colors_bar = plt.cm.Reds(np.linspace(0.4, 0.8, len(importance_df)))
    elif row_idx == 1:  # O3 Anomaly - Blue/Cyan
        colors_bar = plt.cm.Blues(np.linspace(0.4, 0.8, len(importance_df)))
    else:  # CEI - Green
        colors_bar = plt.cm.Greens(np.linspace(0.4, 0.8, len(importance_df)))
    
    ax_left.barh(importance_df['feature'], importance_df['importance'], color=colors_bar)
    ax_left.set_xlabel('Mean |SHAP|', fontsize=10, fontweight='bold')
    # Add title with target variable name
    ax_left.set_title(target_label, fontsize=11, fontweight='bold', pad=10)
    # Add label outside the frame
    ax_left.text(-0.15, 1.05, f'({chr(97+row_idx*2)})', transform=ax_left.transAxes,
                 fontsize=11, fontweight='bold', verticalalignment='bottom')
    ax_left.tick_params(axis='both', labelsize=9)
    
    # Right: SHAP bee swarm plot (sorted by importance)
    ax_right = axes[row_idx, 1]
    
    # Get sorted feature indices
    sorted_indices = importance_df['idx'].values
    sorted_labels = importance_df['feature'].values
    
    # Plot bee swarm in sorted order
    for plot_pos, (orig_idx, feature_label) in enumerate(zip(sorted_indices, sorted_labels)):
        y_vals = shap_values[:, orig_idx]
        x_vals = X[:, orig_idx]
        
        # Color by feature value (low=blue, high=red)
        x_norm = (x_vals - x_vals.min()) / (x_vals.max() - x_vals.min() + 1e-6)
        colors = plt.cm.coolwarm(x_norm)
        
        # Add jitter
        y_jitter = y_vals + np.random.normal(0, 0.02, size=len(y_vals))
        ax_right.scatter(y_jitter, [plot_pos] * len(y_vals), c=colors, s=15, alpha=0.6, edgecolors='none')
    
    ax_right.set_yticks(range(len(sorted_labels)))
    ax_right.set_yticklabels(sorted_labels)
    ax_right.set_xlabel('SHAP Value', fontsize=10, fontweight='bold')
    # Add label outside the frame
    ax_right.text(-0.15, 1.05, f'({chr(98+row_idx*2)})', transform=ax_right.transAxes,
                  fontsize=11, fontweight='bold', verticalalignment='bottom')
    ax_right.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax_right.tick_params(axis='both', labelsize=9)
    ax_right.grid(axis='x', alpha=0.3, linestyle=':')

plt.tight_layout(pad=0.5, h_pad=1.0, w_pad=0.8)
fig.savefig(f'{OUT}/nanning_shap_feature_importance_combined.png', dpi=300, bbox_inches='tight')
print('Saved: nanning_shap_feature_importance_combined.png')
plt.close()
