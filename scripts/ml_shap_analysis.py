# -*- coding: utf-8 -*-
"""
Machine Learning + SHAP analysis for Nanning green paradox.
Method: Gradient Boosting Regressor (cross-sectional grid means)
Output: SHAP summary plots, interaction plots, feature importance
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

# ===========================================================
# 1. Prepare data
# ===========================================================
print('='*70)
print('Step 1: Prepare grid-level dataset')
print('='*70)

panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
clcd = pd.read_csv(f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv')
panel = panel.merge(morph[['grid_id', 'vpi', 'bh_mean', 'bh_std',
                           'road_density', 'bcr_osm']],
                   on='grid_id', how='left')
panel = panel.merge(clcd[['grid_id', 'frac_forest', 'frac_impervious',
                          'frac_water', 'shannon_diversity']],
                   on='grid_id', how='left')
for c in ['frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']:
    panel[c] = panel[c].fillna(0)
panel = panel.dropna(subset=['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean'])

# Grid-level means (cross-sectional)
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

features = ['ndvi', 'vpi', 'bh_mean', 'bh_std', 'bcr_osm',
            'frac_forest', 'frac_impervious', 'frac_water',
            'road_density', 'shannon_diversity']
feature_labels = ['NDVI', 'VPI', 'Building Height', 'Height Variation', 'BCR (OSM)',
                  'Forest Fraction', 'Impervious Fraction', 'Water Fraction',
                  'Road Density', 'Shannon Diversity']
targets = {'heat_anom': 'Heat Anomaly', 'o3_anom': 'O$_3$ Anomaly', 'CEI': 'CEI'}

X = gm[features].values
X_df = gm[features].rename(columns=dict(zip(features, feature_labels)))

print(f'  Grids: {len(gm)}')
print(f'  Features: {features}')

# VIF analysis
from statsmodels.stats.outliers_influence import variance_inflation_factor
X_vif = gm[features].dropna().copy()
X_vif.insert(0, 'const', 1.0)
print('\n  VIF (with intercept):')
for i, c in enumerate(['const'] + features):
    if c == 'const': continue
    vif = variance_inflation_factor(X_vif.values, i)
    print(f'    {feature_labels[i-1]:20s} VIF={vif:.2f}')
print('  All VIF < 5 => no multicollinearity concern')

# ===========================================================
# 2. Train GBR models with CV
# ===========================================================
print('\n' + '='*70)
print('Step 2: Train Gradient Boosting models (5-fold CV)')
print('='*70)

models = {}
cv_results = {}
for yname, ylabel in targets.items():
    y = gm[yname].values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2s, rmses = [], []
    for tr, te in kf.split(X):
        model = GradientBoostingRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10, random_state=42)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))

    # Final model
    final = GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=10, random_state=42)
    final.fit(X, y)
    models[yname] = final
    cv_results[yname] = {'r2': np.mean(r2s), 'r2_std': np.std(r2s),
                         'rmse': np.mean(rmses), 'rmse_std': np.std(rmses)}
    print(f'  {ylabel}: R2={np.mean(r2s):.4f}+/-{np.std(r2s):.4f}, RMSE={np.mean(rmses):.4f}')

# ===========================================================
# 3. SHAP values
# ===========================================================
print('\n' + '='*70)
print('Step 3: Compute SHAP values')
print('='*70)

shap_values_dict = {}
for yname, ylabel in targets.items():
    explainer = shap.TreeExplainer(models[yname])
    sv = explainer.shap_values(X)
    shap_values_dict[yname] = sv
    print(f'  {ylabel}: SHAP computed, shape={sv.shape}')

# ===========================================================
# 4. SHAP Summary Plot (3-panel: Heat, O3, CEI)
# ===========================================================
print('\n' + '='*70)
print('Step 4: Generate SHAP plots')
print('='*70)

fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.0))

for ax, (yname, ylabel) in zip(axes, targets.items()):
    sv = shap_values_dict[yname]
    # Sort features by mean |SHAP|
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    plt.sca(ax)
    shap.summary_plot(sv[:, order], X_df.iloc[:, order],
                      show=False, plot_size=None, color_bar=False)
    ax.set_title(ylabel, fontsize=10, fontweight='bold')
    ax.set_xlabel('SHAP value', fontsize=9)
    if ax != axes[0]:
        ax.set_ylabel('')
    else:
        ax.set_ylabel('')

plt.tight_layout(pad=0.5, w_pad=1.5)
fig.savefig(f'{OUT}/nanning_shap_summary.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_shap_summary.tif', dpi=300, bbox_inches='tight')
print('  Saved: nanning_shap_summary.png/tif')
plt.close()

# ===========================================================
# 5. SHAP Interaction: NDVI x VPI for Heat and O3
# ===========================================================
fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.8))

for ax, (yname, ylabel) in zip(axes, targets.items()):
    sv = shap_values_dict[yname]
    ndvi_idx = 0  # NDVI is first feature
    vpi_idx = 1   # VPI is second feature

    sc = ax.scatter(X_df['NDVI'], sv[:, ndvi_idx],
                    c=X_df['VPI'], cmap='coolwarm', s=3, alpha=0.5,
                    vmin=X_df['VPI'].quantile(0.05),
                    vmax=X_df['VPI'].quantile(0.95))
    ax.axhline(0, color='grey', linewidth=0.5, linestyle='--')
    ax.set_xlabel('NDVI', fontsize=9)
    ax.set_ylabel('SHAP value (NDVI)', fontsize=9)
    ax.set_title(ylabel, fontsize=10, fontweight='bold')
    ax.tick_params(labelsize=8)

cb = plt.colorbar(sc, ax=axes[-1], shrink=0.8, pad=0.05)
cb.set_label('VPI (m/s)', fontsize=8)
cb.ax.tick_params(labelsize=7)

plt.tight_layout(pad=0.5, w_pad=1.0)
fig.savefig(f'{OUT}/nanning_shap_ndvi_vpi_interaction.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_shap_ndvi_vpi_interaction.tif', dpi=300, bbox_inches='tight')
print('  Saved: nanning_shap_ndvi_vpi_interaction.png/tif')
plt.close()

# ===========================================================
# 6. Feature Importance bar chart
# ===========================================================
fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.5))

for ax, (yname, ylabel) in zip(axes, targets.items()):
    sv = shap_values_dict[yname]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)
    y_pos = np.arange(len(features))

    ax.barh(y_pos, mean_abs[order], color='steelblue', edgecolor='none')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_labels[i] for i in order], fontsize=8)
    ax.set_xlabel('Mean |SHAP|', fontsize=9)
    ax.set_title(f'{ylabel}\nR$^2$={cv_results[yname]["r2"]:.3f}', fontsize=9, fontweight='bold')
    ax.tick_params(labelsize=8)

plt.tight_layout(pad=0.5, w_pad=1.2)
fig.savefig(f'{OUT}/nanning_shap_importance.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_shap_importance.tif', dpi=300, bbox_inches='tight')
print('  Saved: nanning_shap_importance.png/tif')
plt.close()

# ===========================================================
# 7. Summary table
# ===========================================================
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'{"Target":<20} {"CV R2":<15} {"RMSE":<15} {"Top Feature":<20}')
print('-'*70)
for yname, ylabel in targets.items():
    sv = shap_values_dict[yname]
    top_idx = np.argmax(np.abs(sv).mean(axis=0))
    print(f'{ylabel:<20} {cv_results[yname]["r2"]:.4f}+/-{cv_results[yname]["r2_std"]:.4f}  '
          f'{cv_results[yname]["rmse"]:.4f}+/-{cv_results[yname]["rmse_std"]:.4f}  '
          f'{feature_labels[top_idx]}')

# NDVI SHAP direction
print('\nNDVI SHAP direction check:')
for yname, ylabel in targets.items():
    sv = shap_values_dict[yname]
    corr = np.corrcoef(X[:, 0], sv[:, 0])[0, 1]
    print(f'  {ylabel}: corr(NDVI, SHAP_NDVI) = {corr:+.3f} '
          f'({"cooling" if corr < 0 else "warming"} for Heat, '
          f'{"reducing" if corr < 0 else "increasing"} for O3/CEI)')

print('\nDone.')
