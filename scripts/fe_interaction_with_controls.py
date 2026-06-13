# -*- coding: utf-8 -*-
"""
Fixed Effects Regression with ERA5 meteorological controls
Model: Y_it = β1*NDVI + β2*VPI + β3*NDVI×VPI + β4*ws + β5*blh + β6*ssr + β7*t2m + β8*rh + γ_t + ε_it
Time FE: date×hour (368 periods)
SE: clustered by grid_id
"""
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. Load & merge
# ===========================================================
print('Loading panel data...')
panel = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\nanning_gridhour_panel_full.csv')

vpi = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\nanning_grid_morphology_vpi.csv',
                  usecols=['grid_id', 'vpi'])
panel = panel.merge(vpi, on='grid_id', how='left')

# Drop missing
panel = panel.dropna(subset=['ndvi', 'vpi', 'heat_anom', 'o3_anom', 'CEI',
                             'ws', 'blh', 'ssr', 't2m', 'rh'])
print('  N={:,}, grids={:,}'.format(len(panel), panel['grid_id'].nunique()))

# ===========================================================
# 2. Standardize all variables
# ===========================================================
# Static vars (grid-level)
grid_s = panel.groupby('grid_id')[['ndvi', 'vpi']].first().reset_index()
sc_static = StandardScaler()
grid_s[['ndvi_z', 'vpi_z']] = sc_static.fit_transform(grid_s[['ndvi', 'vpi']])
grid_s['ndvi_x_vpi'] = grid_s['ndvi_z'] * grid_s['vpi_z']
panel = panel.merge(grid_s[['grid_id', 'ndvi_z', 'vpi_z', 'ndvi_x_vpi']], on='grid_id', how='left')

# Time-varying controls (standardize globally)
meteo_vars = ['ws', 'blh', 'ssr', 't2m', 'rh']
sc_meteo = StandardScaler()
panel[[v + '_z' for v in meteo_vars]] = sc_meteo.fit_transform(panel[meteo_vars])

# ===========================================================
# 3. Time FE via Frisch-Waugh demeaning
# ===========================================================
print('Demeaning by time...')
panel['time_id'] = panel['date'].astype(str) + '_' + panel['hour'].astype(str)
n_time = panel['time_id'].nunique()

all_x_vars = ['ndvi_z', 'vpi_z', 'ndvi_x_vpi'] + [v + '_z' for v in meteo_vars]
all_y_vars = ['heat_anom', 'o3_anom', 'CEI']

dm_cols = all_x_vars + all_y_vars
time_means = panel.groupby('time_id')[dm_cols].transform('mean')
for col in dm_cols:
    panel[col + '_dm'] = panel[col] - time_means[col]

print('  Done. Time periods: {}'.format(n_time))

# ===========================================================
# 4. Clustered OLS
# ===========================================================
def ols_clustered(X, y, cluster_ids):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean())**2)
    
    clusters = np.unique(cluster_ids)
    G = len(clusters)
    meat = np.zeros((k, k))
    for g in clusters:
        idx = cluster_ids == g
        Xg = X[idx]
        eg = resid[idx]
        score_g = Xg.T @ eg
        meat += np.outer(score_g, score_g)
    
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cluster = correction * XtX_inv @ meat @ XtX_inv
    se_cluster = np.sqrt(np.diag(V_cluster))
    t_stat = beta / se_cluster
    p_vals = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stat), df=G - 1))
    
    return beta, se_cluster, t_stat, p_vals, r2, n, G

# ===========================================================
# 5. Run models: without controls vs with controls
# ===========================================================
targets = {
    'Heat_Anomaly': 'heat_anom_dm',
    'O3_Anomaly': 'o3_anom_dm',
    'CEI': 'CEI_dm',
}

x_base = ['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm']
x_full = x_base + [v + '_z_dm' for v in meteo_vars]
var_labels_base = ['NDVI', 'VPI', 'NDVI×VPI']
var_labels_full = var_labels_base + ['Wind Speed', 'BLH', 'Solar Rad.', 'Temp. 2m', 'Rel. Humidity']

cluster_ids = panel['grid_id'].values

print('\n' + '='*80)
print('Model A: Without meteorological controls (Time FE only)')
print('Model B: With ERA5 meteorological controls (ws, blh, ssr, t2m, rh) + Time FE')
print('SE: clustered by grid_id')
print('='*80)

for target_label, target_col in targets.items():
    y = panel[target_col].values
    
    print('\n' + '='*80)
    print('  {}'.format(target_label))
    print('='*80)
    
    # Model A: no controls
    X_a = panel[x_base].values
    b_a, se_a, t_a, p_a, r2_a, n_a, G_a = ols_clustered(X_a, y, cluster_ids)
    
    print('\n  Model A (no controls): R2={:.4f}, N={:,}, G={:,}'.format(r2_a, n_a, G_a))
    print('  {:15s} {:>10s} {:>12s} {:>10s} {:>6s}'.format('Variable', 'Coef', 'Cluster SE', 'p-value', 'Sig'))
    print('  ' + '-'*58)
    for i, vn in enumerate(var_labels_base):
        sig = '***' if p_a[i] < 0.001 else ('**' if p_a[i] < 0.01 else ('*' if p_a[i] < 0.05 else ''))
        print('  {:15s} {:10.4f} {:12.4f} {:10.4f} {:>6s}'.format(vn, b_a[i], se_a[i], p_a[i], sig))
    
    # Model B: with controls
    X_b = panel[x_full].values
    b_b, se_b, t_b, p_b, r2_b, n_b, G_b = ols_clustered(X_b, y, cluster_ids)
    
    print('\n  Model B (+ERA5 controls): R2={:.4f}, N={:,}, G={:,}'.format(r2_b, n_b, G_b))
    print('  {:15s} {:>10s} {:>12s} {:>10s} {:>6s}'.format('Variable', 'Coef', 'Cluster SE', 'p-value', 'Sig'))
    print('  ' + '-'*58)
    for i, vn in enumerate(var_labels_full):
        sig = '***' if p_b[i] < 0.001 else ('**' if p_b[i] < 0.01 else ('*' if p_b[i] < 0.05 else ''))
        print('  {:15s} {:10.4f} {:12.4f} {:10.4f} {:>6s}'.format(vn, b_b[i], se_b[i], p_b[i], sig))

print('\nDone.')
