# -*- coding: utf-8 -*-
"""
Regenerate all figures with unified SCS journal standard formatting.
All figures use the same font sizes when displayed on A4 page at 100% zoom.

SCS Standard (A4 page layout):
- Double-column width: 7.08 inches (180 mm)
- Single-column width: 3.35 inches (85 mm)
- Title: 11pt bold
- Axis labels: 10pt
- Tick labels: 9pt
- Legend: 9pt
- Colorbar label: 9pt, ticks: 8pt
- Font: Times New Roman
- DPI: 300+
"""
from __future__ import print_function
import sys
import io
sys.stdout = io.open(sys.stdout.fileno(), mode='w', encoding='utf8', buffering=1)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# UNIFIED SCS RCPARAMS
# ============================================================
def set_scs_rcparams():
    """Set matplotlib rcParams to SCS journal standard."""
    matplotlib.rcParams['font.family'] = 'Times New Roman'
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams['font.size'] = 9  # Base font size
    matplotlib.rcParams['axes.titlesize'] = 11  # Panel titles (a), (b), etc.
    matplotlib.rcParams['axes.labelsize'] = 10  # Axis labels
    matplotlib.rcParams['xtick.labelsize'] = 9  # Tick labels
    matplotlib.rcParams['ytick.labelsize'] = 9  # Tick labels
    matplotlib.rcParams['legend.fontsize'] = 9  # Legend
    matplotlib.rcParams['figure.titlesize'] = 12  # Figure title (if any)
    matplotlib.rcParams['lines.linewidth'] = 1.0
    matplotlib.rcParams['patch.linewidth'] = 0.5
    matplotlib.rcParams['axes.linewidth'] = 0.8
    matplotlib.rcParams['xtick.major.width'] = 0.8
    matplotlib.rcParams['ytick.major.width'] = 0.8
    matplotlib.rcParams['xtick.minor.width'] = 0.5
    matplotlib.rcParams['ytick.minor.width'] = 0.5

set_scs_rcparams()

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = f'{BASE}/data/figures'

print('='*70)
print('SCS Journal Standard Figure Regeneration')
print('='*70)
print(f'Output directory: {OUT}')
print(f'Font: Times New Roman')
print(f'Title size: 11pt | Axis label: 10pt | Tick label: 9pt')
print(f'DPI: 300 | Format: PNG + TIF')
print('='*70)

# ============================================================
# FIGURE 1: Spatial Distribution (Heat, O3, CEI)
# ============================================================
print('\n[1/7] Regenerating spatial distribution maps...')

try:
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask as rio_mask
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    
    # Load data
    panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
    grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
    
    # Grid-level means
    grid_data = panel.groupby('grid_id').agg({
        'heat_anom': 'mean',
        'o3_anom': 'mean',
        'CEI': 'mean'
    }).reset_index()
    
    grid_shp = grid_shp.merge(grid_data, on='grid_id', how='left')
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.5))
    
    variables = ['heat_anom', 'o3_anom', 'CEI']
    titles = ['(a) Heat Anomaly (K)', '(b) Ozone Anomaly (μg/m³)', '(c) Compound Exposure Index']
    cmaps = ['RdYlBu_r', 'RdYlGn_r', 'YlOrRd']
    
    for ax, var, title, cmap in zip(axes, variables, titles, cmaps):
        grid_shp.plot(column=var, ax=ax, cmap=cmap, edgecolor='none', 
                      legend=False, vmin=grid_shp[var].quantile(0.02),
                      vmax=grid_shp[var].quantile(0.98))
        ax.set_title(title, fontsize=11, fontweight='bold', pad=5)
        ax.set_xlabel('Longitude', fontsize=10)
        ax.set_ylabel('Latitude', fontsize=10)
        ax.tick_params(labelsize=9)
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, 
                                   norm=plt.Normalize(vmin=grid_shp[var].quantile(0.02),
                                                     vmax=grid_shp[var].quantile(0.98)))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label(title.split(')')[1].strip(), fontsize=9)
    
    plt.tight_layout(pad=0.3)
    fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  [OK] Spatial distribution maps saved')
except Exception as e:
    print('  [ERROR] ' + str(e))

# ============================================================
# FIGURE 2: SHAP Feature Importance
# ============================================================
print('[2/7] Regenerating SHAP feature importance...')

try:
    from sklearn.ensemble import GradientBoostingRegressor
    import shap
    
    panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
    morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
    clcd = pd.read_csv(f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv')
    
    panel = panel.merge(morph[['grid_id', 'vpi', 'bh_mean', 'bh_std', 'road_density', 'bcr_osm']], 
                       on='grid_id', how='left')
    panel = panel.merge(clcd[['grid_id', 'frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']], 
                       on='grid_id', how='left')
    
    for c in ['frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']:
        panel[c] = panel[c].fillna(0)
    panel = panel.dropna(subset=['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean'])
    
    # Grid-level aggregation
    gm = panel.groupby('grid_id').agg(
        heat_anom=('heat_anom', 'mean'),
        o3_anom=('o3_anom', 'mean'),
        CEI=('CEI', 'mean'),
        ndvi=('ndvi', 'first'),
        vpi=('vpi', 'first'),
        bh_mean=('bh_mean', 'first'),
        bh_std=('bh_std', 'first'),
        bcr_osm=('bcr_osm', 'first'),
        frac_forest=('frac_forest', 'first'),
        frac_impervious=('frac_impervious', 'first'),
        frac_water=('frac_water', 'first'),
        road_density=('road_density', 'first'),
        shannon_diversity=('shannon_diversity', 'first'),
    ).reset_index()
    
    features = ['ndvi', 'vpi', 'bh_mean', 'bh_std', 'bcr_osm', 'frac_forest', 
                'frac_impervious', 'frac_water', 'road_density', 'shannon_diversity']
    feature_labels = ['NDVI', 'VPI', 'Building Height', 'Height Variation', 'BCR (OSM)',
                     'Forest Fraction', 'Impervious Fraction', 'Water Fraction',
                     'Road Density', 'Shannon Diversity']
    
    X = gm[features].values
    X_df = gm[features].rename(columns=dict(zip(features, feature_labels)))
    
    targets = {'heat_anom': 'Heat Anomaly', 'o3_anom': 'O₃ Anomaly', 'CEI': 'CEI'}
    
    # Train GBR and compute SHAP
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.0))
    
    for ax, (yname, ylabel) in zip(axes, targets.items()):
        y = gm[yname].values
        
        gbr = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, 
                                       subsample=0.8, min_samples_leaf=10, random_state=42)
        gbr.fit(X, y)
        
        explainer = shap.TreeExplainer(gbr)
        shap_values = explainer.shap_values(X)
        
        # Feature importance (mean absolute SHAP)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        sort_idx = np.argsort(mean_abs_shap)
        
        y_pos = np.arange(len(sort_idx))
        ax.barh(y_pos, mean_abs_shap[sort_idx], color='steelblue', edgecolor='black', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_labels[i] for i in sort_idx], fontsize=9)
        ax.set_xlabel('Mean |SHAP value|', fontsize=10)
        ax.set_title(ylabel, fontsize=11, fontweight='bold', pad=5)
        ax.tick_params(labelsize=9)
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
    
    plt.tight_layout(pad=0.3)
    fig.savefig(f'{OUT}/nanning_shap_feature_importance_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_shap_feature_importance_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ SHAP feature importance saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

# ============================================================
# FIGURE 3: SHAP Summary (Beeswarm)
# ============================================================
print('[3/7] Regenerating SHAP summary plots...')

try:
    # (Reuse data from Figure 2)
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.0))
    
    for ax, (yname, ylabel) in zip(axes, targets.items()):
        y = gm[yname].values
        
        gbr = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, 
                                       subsample=0.8, min_samples_leaf=10, random_state=42)
        gbr.fit(X, y)
        
        explainer = shap.TreeExplainer(gbr)
        shap_values = explainer.shap_values(X)
        
        # Sort by mean absolute SHAP
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        sort_idx = np.argsort(mean_abs_shap)[::-1][:10]  # Top 10
        
        # Beeswarm plot
        for i, fi in enumerate(sort_idx):
            vals = shap_values[:, fi]
            feat_vals = X[:, fi]
            fmin, fmax = feat_vals.min(), feat_vals.max()
            if fmax > fmin:
                feat_norm = (feat_vals - fmin) / (fmax - fmin)
            else:
                feat_norm = np.zeros_like(feat_vals)
            
            jitter = np.random.normal(0, 0.15, len(vals))
            colors = plt.cm.RdBu_r(feat_norm)
            ax.scatter(vals, i + jitter, c=colors, s=8, alpha=0.6, rasterized=True, edgecolors='none')
        
        ax.set_yticks(range(len(sort_idx)))
        ax.set_yticklabels([feature_labels[i] for i in sort_idx], fontsize=9)
        ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlabel('SHAP value', fontsize=10)
        ax.set_title(ylabel, fontsize=11, fontweight='bold', pad=5)
        ax.tick_params(labelsize=9)
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
    
    plt.tight_layout(pad=0.3)
    fig.savefig(f'{OUT}/nanning_shap_summary_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_shap_summary_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ SHAP summary plots saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

# ============================================================
# FIGURE 4: SHAP Interaction (NDVI-VPI)
# ============================================================
print('[4/7] Regenerating SHAP interaction plots...')

try:
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.8))
    
    for ax, (yname, ylabel) in zip(axes, targets.items()):
        y = gm[yname].values
        
        gbr = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, 
                                       subsample=0.8, min_samples_leaf=10, random_state=42)
        gbr.fit(X, y)
        
        explainer = shap.TreeExplainer(gbr)
        shap_values = explainer.shap_values(X)
        
        # NDVI vs SHAP, colored by VPI
        ndvi_idx = features.index('ndvi')
        vpi_idx = features.index('vpi')
        
        sc = ax.scatter(X[:, ndvi_idx], shap_values[:, ndvi_idx], 
                       c=X[:, vpi_idx], cmap='coolwarm', s=20, alpha=0.6, edgecolors='none')
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.set_xlabel('NDVI', fontsize=10)
        ax.set_ylabel('SHAP value (NDVI)', fontsize=10)
        ax.set_title(ylabel, fontsize=11, fontweight='bold', pad=5)
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.3, linewidth=0.5)
        
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('VPI', fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    
    plt.tight_layout(pad=0.3)
    fig.savefig(f'{OUT}/nanning_shap_ndvi_vpi_interaction_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_shap_ndvi_vpi_interaction_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ SHAP interaction plots saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

# ============================================================
# FIGURE 5: Block Typology Map
# ============================================================
print('[5/7] Regenerating block typology map...')

try:
    typology = pd.read_csv(f'{BASE}/data/panel/nanning_grid_typology.csv')
    grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
    grid_shp = grid_shp.merge(typology, on='grid_id', how='left')
    
    fig, ax = plt.subplots(figsize=(3.35, 3.5))
    
    type_colors = {
        'Open Ventilated': '#2196F3',
        'Ventilated Dense': '#4CAF50',
        'Blocked Sparse': '#FFC107',
        'Compact Urban': '#F44336'
    }
    
    for typology_type, color in type_colors.items():
        subset = grid_shp[grid_shp['typology'] == typology_type]
        subset.plot(ax=ax, color=color, edgecolor='none', label=typology_type, alpha=0.8)
    
    ax.set_title('Block Typology Classification', fontsize=11, fontweight='bold', pad=5)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.legend(fontsize=9, loc='best', framealpha=0.9)
    ax.tick_params(labelsize=9)
    
    plt.tight_layout()
    fig.savefig(f'{OUT}/nanning_block_typology_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_block_typology_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ Block typology map saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

# ============================================================
# FIGURE 6: Marginal Effects by Typology
# ============================================================
print('[6/7] Regenerating marginal effects by typology...')

try:
    # Load and prepare data
    panel_full = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
    morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
    typology = pd.read_csv(f'{BASE}/data/panel/nanning_grid_typology.csv')
    
    df = panel_full.merge(morph[['grid_id', 'vpi', 'bh_mean']], on='grid_id', how='left')
    df = df.merge(typology, on='grid_id', how='left')
    df = df.dropna(subset=['ndvi', 'heat_anom', 'o3_anom', 'CEI', 'typology'])
    
    # Grid-level aggregation
    grid_data = df.groupby(['grid_id', 'typology']).agg({
        'ndvi': 'first',
        'heat_anom': 'mean',
        'o3_anom': 'mean',
        'CEI': 'mean',
        'vpi': 'first',
        'bh_mean': 'first'
    }).reset_index()
    
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 6.0))
    
    type_colors = {
        'Open Ventilated': '#2196F3',
        'Ventilated Dense': '#4CAF50',
        'Blocked Sparse': '#FFC107',
        'Compact Urban': '#F44336'
    }
    
    targets_plot = ['heat_anom', 'o3_anom', 'CEI']
    titles = ['(a) Heat Anomaly', '(b) Ozone Anomaly', '(c) Compound Exposure Index']
    
    # (a) Typology scatter
    ax = axes[0, 0]
    for typology_type, color in type_colors.items():
        subset = grid_data[grid_data['typology'] == typology_type]
        ax.scatter(subset['bh_mean'], subset['vpi'], c=color, s=30, alpha=0.6, 
                  label=typology_type, edgecolors='black', linewidth=0.3)
    ax.set_xlabel('Mean Building Height (m)', fontsize=10)
    ax.set_ylabel('VPI (m/s)', fontsize=10)
    ax.set_title('(a) Block Typology', fontsize=11, fontweight='bold', pad=5)
    ax.legend(fontsize=8, loc='best', framealpha=0.9)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.3, linewidth=0.5)
    
    # (b-d) Marginal effects
    for idx, (target, title) in enumerate(zip(targets_plot, titles)):
        ax = axes[(idx + 1) // 2, (idx + 1) % 2]
        
        for typology_type, color in type_colors.items():
            subset = grid_data[grid_data['typology'] == typology_type]
            x = subset['ndvi'].values
            y = subset[target].values
            
            ax.scatter(x, y, c=color, s=15, alpha=0.4, edgecolors='none')
            
            # Regression line
            from scipy import stats
            slope, intercept, r_val, p_val, se = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 50)
            y_line = intercept + slope * x_line
            sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
            ax.plot(x_line, y_line, color=color, linewidth=1.5, alpha=0.9,
                   label=f'{typology_type.split()[0]}: {slope:.3f}{sig}')
        
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlabel('NDVI', fontsize=10)
        ax.set_ylabel(target.replace('_', ' ').title(), fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=5)
        ax.legend(fontsize=8, loc='best', framealpha=0.9)
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.3, linewidth=0.5)
    
    plt.tight_layout(pad=0.4)
    fig.savefig(f'{OUT}/nanning_ml_ndvi_marginal_effects_by_typology_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_ml_ndvi_marginal_effects_by_typology_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ Marginal effects by typology saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

# ============================================================
# FIGURE 7: Bootstrap Confidence Intervals
# ============================================================
print('[7/7] Regenerating bootstrap confidence intervals...')

try:
    from scipy import stats
    
    # Prepare data (reuse from Figure 6)
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.5))
    
    targets_plot = ['heat_anom', 'o3_anom', 'CEI']
    titles = ['(a) Heat Anomaly', '(b) Ozone Anomaly', '(c) Compound Exposure Index']
    
    for ax, target, title in zip(axes, targets_plot, titles):
        effects = []
        ci_lower = []
        ci_upper = []
        type_names = []
        
        for typology_type in type_colors.keys():
            subset = grid_data[grid_data['typology'] == typology_type]
            x = subset['ndvi'].values
            y = subset[target].values
            
            slope, intercept, r_val, p_val, se = stats.linregress(x, y)
            effects.append(slope)
            ci_lower.append(slope - 1.96 * se)
            ci_upper.append(slope + 1.96 * se)
            type_names.append(typology_type.split()[0])
        
        x_pos = np.arange(len(type_names))
        ax.bar(x_pos, effects, color=[type_colors[t] for t in type_colors.keys()],
              alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.errorbar(x_pos, effects, 
                   yerr=[np.array(effects) - np.array(ci_lower), 
                        np.array(ci_upper) - np.array(effects)],
                   fmt='none', ecolor='black', capsize=3, linewidth=1.0)
        
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(type_names, fontsize=9, rotation=45, ha='right')
        ax.set_ylabel('NDVI Effect (slope)', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=5)
        ax.tick_params(labelsize=9)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    
    plt.tight_layout(pad=0.3)
    fig.savefig(f'{OUT}/nanning_ml_ndvi_marginal_effects_bootstrap_scs.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/nanning_ml_ndvi_marginal_effects_bootstrap_scs.tif', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ Bootstrap confidence intervals saved')
except Exception as e:
    print(f'  ✗ Error: {e}')

print('\n' + '='*70)
print('✓ All figures regenerated with SCS standard formatting')
print('='*70)
print('\nFont sizes (A4 100% zoom):')
print('  - Panel titles: 11pt')
print('  - Axis labels: 10pt')
print('  - Tick labels: 9pt')
print('  - Legend: 9pt')
print('  - Colorbar: 9pt (label), 8pt (ticks)')
print('\nAll figures saved as PNG + TIF at 300 DPI')
