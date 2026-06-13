# -*- coding: utf-8 -*-
"""
Fixed Effects Regression: correct control variable selection
- Heat_Anomaly: controls = blh, ssr, rh (exclude t2m: used to build heat_anom)
- O3_Anomaly:   controls = blh, ssr, t2m, rh (all valid)
- CEI:          controls = blh, ssr, rh (exclude t2m: used to build t2m_pctl -> CEI)
Note: ws excluded from all models since VPI is derived from V_ref (wind speed)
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
panel = panel.dropna(subset=['ndvi', 'vpi', 'heat_anom', 'o3_anom', 'CEI',
                             'blh', 'ssr', 't2m', 'rh'])
print('  N={:,}, grids={:,}'.format(len(panel), panel['grid_id'].nunique()))

# ===========================================================
# 2. Standardize
# ===========================================================
grid_s = panel.groupby('grid_id')[['ndvi', 'vpi']].first().reset_index()
sc = StandardScaler()
grid_s[['ndvi_z', 'vpi_z']] = sc.fit_transform(grid_s[['ndvi', 'vpi']])
grid_s['ndvi_x_vpi'] = grid_s['ndvi_z'] * grid_s['vpi_z']
panel = panel.merge(grid_s[['grid_id', 'ndvi_z', 'vpi_z', 'ndvi_x_vpi']], on='grid_id', how='left')

meteo_all = ['blh', 'ssr', 't2m', 'rh']
sc_m = StandardScaler()
panel[[v + '_z' for v in meteo_all]] = sc_m.fit_transform(panel[meteo_all])

# ===========================================================
# 3. Time FE demeaning
# ===========================================================
print('Demeaning by time...')
panel['time_id'] = panel['date'].astype(str) + '_' + panel['hour'].astype(str)
n_time = panel['time_id'].nunique()

core_vars = ['ndvi_z', 'vpi_z', 'ndvi_x_vpi']
meteo_z = [v + '_z' for v in meteo_all]
y_vars = ['heat_anom', 'o3_anom', 'CEI']
all_dm = core_vars + meteo_z + y_vars

tm = panel.groupby('time_id')[all_dm].transform('mean')
for col in all_dm:
    panel[col + '_dm'] = panel[col] - tm[col]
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
        sg = Xg.T @ eg
        meat += np.outer(sg, sg)
    
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t_stat = beta / se
    p_vals = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stat), df=G - 1))
    return beta, se, t_stat, p_vals, r2, n, G

# ===========================================================
# 5. Model specifications per target
# ===========================================================
specs = {
    'Heat_Anomaly': {
        'y': 'heat_anom_dm',
        'x_labels': ['NDVI', 'VPI', 'NDVI×VPI', 'BLH', 'Solar Rad.', 'Rel. Humidity'],
        'x_cols': ['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm', 'blh_z_dm', 'ssr_z_dm', 'rh_z_dm'],
        'note': 'Controls: BLH, SSR, RH (t2m excluded: used to construct heat_anom)',
    },
    'O3_Anomaly': {
        'y': 'o3_anom_dm',
        'x_labels': ['NDVI', 'VPI', 'NDVI×VPI', 'BLH', 'Solar Rad.', 'Temp. 2m', 'Rel. Humidity'],
        'x_cols': ['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm', 'blh_z_dm', 'ssr_z_dm', 't2m_z_dm', 'rh_z_dm'],
        'note': 'Controls: BLH, SSR, T2m, RH (all valid)',
    },
    'CEI': {
        'y': 'CEI_dm',
        'x_labels': ['NDVI', 'VPI', 'NDVI×VPI', 'BLH', 'Solar Rad.', 'Rel. Humidity'],
        'x_cols': ['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm', 'blh_z_dm', 'ssr_z_dm', 'rh_z_dm'],
        'note': 'Controls: BLH, SSR, RH (t2m excluded: used to construct CEI via t2m_pctl)',
    },
}

cluster_ids = panel['grid_id'].values

print('\n' + '='*80)
print('NDVI × VPI Interaction | Time FE | Correct ERA5 Controls | Clustered SE')
print('='*80)

for target_label, spec in specs.items():
    y = panel[spec['y']].values
    X = panel[spec['x_cols']].values
    labels = spec['x_labels']
    
    beta, se, t_stat, p_vals, r2, n, G = ols_clustered(X, y, cluster_ids)
    
    print('\n--- {} ---'.format(target_label))
    print('  {}'.format(spec['note']))
    print('  R2(within)={:.4f}, N={:,}, Clusters={:,}, Time periods={}'.format(r2, n, G, n_time))
    print('  {:15s} {:>10s} {:>12s} {:>10s} {:>6s}'.format('Variable', 'Coef', 'Cluster SE', 'p-value', 'Sig'))
    print('  ' + '-'*58)
    for i, vn in enumerate(labels):
        sig = '***' if p_vals[i] < 0.001 else ('**' if p_vals[i] < 0.01 else ('*' if p_vals[i] < 0.05 else ('.' if p_vals[i] < 0.1 else '')))
        print('  {:15s} {:10.4f} {:12.4f} {:10.4f} {:>6s}'.format(vn, beta[i], se[i], p_vals[i], sig))

print('\nDone.')
