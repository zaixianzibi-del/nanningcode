# -*- coding: utf-8 -*-
"""
ML-based interaction analysis for Shanghai panel data
Uses LightGBM + SHAP interaction values to quantify NDVI×VPI interaction
- Heat_Anomaly: Landsat 30m LST (cross-section, 673 grids)
- O3_Anomaly: CHAP hourly 1km (panel, 246K obs)
- CEI: heat_pctl(30m static) × o3_pctl(hourly) → hourly panel (246K obs)
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8

OUT = r'E:\南宁市街区尺度绿色悖论\data\figures'

# ===========================================================
# 1. Load data
# ===========================================================
print('='*70)
print('Step 1: Load data')
print('='*70)

static = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')

spatial_feats = ['NDVI_Mean', 'VPI', 'Building_Height_Mean', 'Building_Density',
                 'Impervious_Frac', 'Major_Road_Density', 'Traffic_POI_Density']

# ---- Heat_Anomaly: Landsat 30m LST cross-section ----
heat_cs = static[['grid_id'] + spatial_feats + ['LST_Mean']].dropna()
heat_cs['Heat_Anomaly'] = heat_cs['LST_Mean'] - heat_cs['LST_Mean'].mean()
print('  Heat cross-section (Landsat 30m): {} grids'.format(len(heat_cs)))
print('  LST_Mean: mean={:.2f}, std={:.2f}'.format(
    heat_cs['LST_Mean'].mean(), heat_cs['LST_Mean'].std()))
print('  Heat_Anomaly: mean={:.3f}, std={:.3f}'.format(
    heat_cs['Heat_Anomaly'].mean(), heat_cs['Heat_Anomaly'].std()))

# ---- O3 hourly panel ----
o3p = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_o3_hourly_panel.csv')
o3p = o3p.merge(static[['grid_id'] + spatial_feats + ['LST_Mean']],
                on='grid_id', how='left', suffixes=('', '_static'))
if 'NDVI_Mean' in o3p.columns and 'NDVI' in o3p.columns:
    o3p['NDVI_Mean'] = o3p['NDVI_Mean'].fillna(o3p['NDVI'])
o3p = o3p.dropna(subset=['NDVI_Mean', 'VPI', 'O3_Anomaly', 'LST_Mean'])

o3p['date_id'] = LabelEncoder().fit_transform(o3p['date'])
print('  O3 hourly panel: {:,} rows, {} grids'.format(len(o3p), o3p['grid_id'].nunique()))

# ---- CEI: heat_pctl(30m) × o3_pctl(hourly) → hourly panel ----
print('\n  Computing hourly CEI...')
# heat_pctl: static percentile from Landsat 30m LST
o3p['heat_pctl'] = o3p['LST_Mean'].rank(pct=True)

# o3_pctl: percentile within each time slot
o3p['o3_pctl'] = o3p.groupby('time_id')['O3'].rank(pct=True)

# CEI = heat_pctl × o3_pctl
o3p['CEI'] = o3p['heat_pctl'] * o3p['o3_pctl']
print('  CEI (hourly): mean={:.3f}, std={:.3f}'.format(
    o3p['CEI'].mean(), o3p['CEI'].std()))
print('  heat_pctl: mean={:.3f}, std={:.3f}'.format(
    o3p['heat_pctl'].mean(), o3p['heat_pctl'].std()))
print('  o3_pctl per slot: mean={:.3f}'.format(o3p['o3_pctl'].mean()))

# ===========================================================
# 2. Train LightGBM for each target
# ===========================================================
print('\n' + '='*70)
print('Step 2: LightGBM + SHAP')
print('='*70)

targets = {
    'Heat_Anomaly': {'df': heat_cs, 'time_feats': [], 'label': 'Heat Anomaly (30m)'},
    'O3_Anomaly':   {'df': o3p, 'time_feats': ['date_id', 'hour'], 'label': 'O$_3$ Anomaly'},
    'CEI':          {'df': o3p, 'time_feats': ['date_id', 'hour'], 'label': 'CEI (hourly)'},
}

results = {}
for tname, cfg in targets.items():
    print('\n--- {} ---'.format(tname))
    df = cfg['df']
    feats = spatial_feats + cfg['time_feats']
    X = df[feats].values
    y = df[tname].values
    
    # LightGBM
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'min_child_samples': 50,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'n_jobs': -1,
        'verbose': -1,
    }
    
    model = lgb.LGBMRegressor(n_estimators=300, **params)
    model.fit(X, y)
    
    y_pred = model.predict(X)
    r2 = 1 - np.sum((y - y_pred)**2) / np.sum((y - y.mean())**2)
    print('  R2 = {:.4f}'.format(r2))
    
    # SHAP values (use only spatial features for interpretation)
    # Sample for speed
    n_sample = min(5000, len(df))
    np.random.seed(42)
    idx = np.random.choice(len(df), n_sample, replace=False)
    X_sample = df.iloc[idx][feats].values
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # SHAP interaction values (spatial features only)
    # Use smaller sample for interaction
    n_int = min(2000, n_sample)
    X_int = X_sample[:n_int]
    shap_inter = explainer.shap_interaction_values(X_int)
    
    # NDVI index = 0, VPI index = 1
    ndvi_idx = feats.index('NDVI_Mean')
    vpi_idx = feats.index('VPI')
    
    inter_vals = shap_inter[:, ndvi_idx, vpi_idx]
    print('  SHAP interaction NDVI×VPI: mean={:.4f}, std={:.4f}'.format(
        inter_vals.mean(), inter_vals.std()))
    print('  Mean absolute: {:.4f}'.format(np.abs(inter_vals).mean()))
    
    # t-test: is interaction mean != 0?
    from scipy import stats
    t_stat, p_val = stats.ttest_1samp(inter_vals, 0)
    print('  t-test: t={:.2f}, p={:.4f}'.format(t_stat, p_val))
    
    results[tname] = {
        'model': model, 'feats': feats, 'r2': r2,
        'shap_values': shap_values, 'X_sample': X_sample,
        'shap_inter': shap_inter, 'X_int': X_int,
        'inter_vals': inter_vals, 'n_int': n_int,
        'ndvi_idx': ndvi_idx, 'vpi_idx': vpi_idx,
        'spatial_feats': spatial_feats,
        't_stat': t_stat, 'p_val': p_val,
        'label': cfg['label'],
    }

# ===========================================================
# 3. Figure: SHAP interaction plots
# ===========================================================
print('\nGenerating figures...')

fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))

target_order = ['Heat_Anomaly', 'O3_Anomaly', 'CEI']
panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

for col, tname in enumerate(target_order):
    r = results[tname]
    feats = r['feats']
    ndvi_idx = r['ndvi_idx']
    vpi_idx = r['vpi_idx']
    
    # Row 1: SHAP interaction scatter (NDVI×VPI)
    ax = axes[0, col]
    inter_vals = r['shap_inter'][:, ndvi_idx, vpi_idx]
    vpi_vals = r['X_int'][:, vpi_idx]
    
    sc = ax.scatter(vpi_vals, inter_vals, c=r['X_int'][:, ndvi_idx],
                    cmap='RdYlGn', s=8, alpha=0.6, edgecolors='none')
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel('VPI')
    ax.set_ylabel('SHAP interaction (NDVI×VPI)')
    ax.set_title('{} {}'.format(panel_labels[col], r['label']), fontweight='bold')
    
    # Add mean annotation
    mean_int = inter_vals.mean()
    p = r['p_val']
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
    ax.text(0.05, 0.95, 'Mean={:.3f}{}\np={:.3f}'.format(mean_int, sig, p),
            transform=ax.transAxes, va='top', fontsize=7,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    cb = plt.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label('NDVI', fontsize=7)
    
    # Row 2: PDP-style — NDVI marginal effect by VPI tercile
    ax2 = axes[1, col]
    # For panel data, use grid-level means; for cross-section, use directly
    df_plot = targets[tname]['df'].copy()
    if 'time_id' in df_plot.columns:
        df_plot = df_plot.groupby('grid_id').agg(
            NDVI_Mean=('NDVI_Mean', 'first'),
            VPI=('VPI', 'first'),
            **{tname: (tname, 'mean')}
        ).reset_index()
    
    # VPI terciles
    vpi_q = df_plot['VPI'].quantile([0.33, 0.67]).values
    df_plot['vpi_grp'] = pd.cut(df_plot['VPI'], bins=[-np.inf, vpi_q[0], vpi_q[1], np.inf],
                                labels=['Low VPI', 'Mid VPI', 'High VPI'])
    
    colors = {'Low VPI': '#d62728', 'Mid VPI': '#ff7f0e', 'High VPI': '#2ca02c'}
    
    for grp in ['Low VPI', 'Mid VPI', 'High VPI']:
        sub = df_plot[df_plot['vpi_grp'] == grp].copy()
        # Bin NDVI
        sub['ndvi_bin'] = pd.qcut(sub['NDVI_Mean'], 10, duplicates='drop')
        binned = sub.groupby('ndvi_bin').agg(
            ndvi_mean=('NDVI_Mean', 'mean'),
            y_mean=(tname, 'mean'),
            y_se=(tname, 'sem')
        ).dropna()
        ax2.plot(binned['ndvi_mean'], binned['y_mean'], 'o-',
                 color=colors[grp], label=grp, markersize=4, lw=1.5)
        ax2.fill_between(binned['ndvi_mean'],
                         binned['y_mean'] - 1.96 * binned['y_se'],
                         binned['y_mean'] + 1.96 * binned['y_se'],
                         color=colors[grp], alpha=0.15)
    
    ax2.set_xlabel('NDVI')
    ax2.set_ylabel(r['label'])
    ax2.set_title('{} NDVI effect by VPI level'.format(panel_labels[col + 3]),
                  fontweight='bold')
    ax2.legend(fontsize=7, loc='best')

plt.tight_layout()
fig.savefig(f'{OUT}/shap_interaction_ndvi_vpi_panel.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/shap_interaction_ndvi_vpi_panel.tif', dpi=300, bbox_inches='tight')
print('  Saved: shap_interaction_ndvi_vpi_panel.png/tif')

# ===========================================================
# 4. Summary table
# ===========================================================
print('\n' + '='*78)
print('SUMMARY: ML-based NDVI×VPI Interaction Analysis')
print('Method: LightGBM + SHAP interaction values')
print('='*78)
print()
print('{:20s} {:>12s} {:>15s} {:>10s} {:>12s} {:>8s}'.format(
    'Target', 'R2', 'SHAP inter mean', 't-stat', 'p-value', 'Sig'))
print('-'*80)
for tname in target_order:
    r = results[tname]
    sig = '***' if r['p_val'] < 0.001 else ('**' if r['p_val'] < 0.01 else ('*' if r['p_val'] < 0.05 else ''))
    print('{:20s} {:12.4f} {:15.4f} {:10.2f} {:12.4f} {:>8s}'.format(
        tname, r['r2'], r['inter_vals'].mean(), r['t_stat'], r['p_val'], sig))

# Feature importance ranking
print('\n--- SHAP feature importance (spatial features only) ---')
for tname in target_order:
    r = results[tname]
    feat_names = r['feats']
    sv = r['shap_values']
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(-imp)
    print('\n{}:'.format(tname))
    for j in order[:7]:
        print('  {:25s} |SHAP|={:.4f}'.format(feat_names[j], imp[j]))

plt.close('all')
print('\nDone.')
