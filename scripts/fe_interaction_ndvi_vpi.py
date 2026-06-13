# -*- coding: utf-8 -*-
"""
Fixed Effects Regression: NDVI × VPI interaction
Model: Y_it = β1*NDVI_i + β2*VPI_i + β3*NDVI_i×VPI_i + γ_date + γ_hour + ε_it
Standard errors clustered by grid_id
"""
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. Load panel data
# ===========================================================
print('Loading panel data...')
panel = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\nanning_gridhour_panel_full.csv')
print('  Panel: {:,} rows, {} grids, {} dates'.format(
    len(panel), panel['grid_id'].nunique(), panel['date'].nunique()))

# Load VPI
vpi = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\nanning_grid_morphology_vpi.csv',
                  usecols=['grid_id', 'vpi', 'bcr_cnbh', 'bh_mean'])
print('  VPI file: {} grids'.format(len(vpi)))

# Merge
panel = panel.merge(vpi[['grid_id', 'vpi']], on='grid_id', how='left')

# Drop rows with missing key variables
panel = panel.dropna(subset=['ndvi', 'vpi', 'heat_anom', 'o3_anom', 'CEI'])
print('  After dropna: {:,} rows'.format(len(panel)))

# ===========================================================
# 2. Standardize NDVI and VPI (cross-sectional, then broadcast)
# ===========================================================
# Get grid-level means for standardization
grid_static = panel.groupby('grid_id')[['ndvi', 'vpi']].first().reset_index()
scaler = StandardScaler()
grid_static[['ndvi_z', 'vpi_z']] = scaler.fit_transform(grid_static[['ndvi', 'vpi']])
grid_static['ndvi_x_vpi'] = grid_static['ndvi_z'] * grid_static['vpi_z']

# Merge back
panel = panel.merge(grid_static[['grid_id', 'ndvi_z', 'vpi_z', 'ndvi_x_vpi']], on='grid_id', how='left')

# ===========================================================
# 3. Create time dummies (date + hour FE)
# ===========================================================
print('\nCreating fixed effects...')
# Use deviation coding: absorb date and hour FE via demeaning
# For large datasets, use Frisch-Waugh: demean Y and X by time groups

# Create time_id = date + hour
panel['time_id'] = panel['date'].astype(str) + '_' + panel['hour'].astype(str)
n_time = panel['time_id'].nunique()
print('  Time periods: {}'.format(n_time))

# Demean by time (absorb time FE)
time_means = panel.groupby('time_id')[['heat_anom', 'o3_anom', 'CEI',
                                        'ndvi_z', 'vpi_z', 'ndvi_x_vpi']].transform('mean')
panel['heat_anom_dm'] = panel['heat_anom'] - time_means['heat_anom']
panel['o3_anom_dm'] = panel['o3_anom'] - time_means['o3_anom']
panel['CEI_dm'] = panel['CEI'] - time_means['CEI']
panel['ndvi_z_dm'] = panel['ndvi_z'] - time_means['ndvi_z']
panel['vpi_z_dm'] = panel['vpi_z'] - time_means['vpi_z']
panel['ndvi_x_vpi_dm'] = panel['ndvi_x_vpi'] - time_means['ndvi_x_vpi']

print('  Time demeaning done.')

# ===========================================================
# 4. OLS with clustered standard errors
# ===========================================================
def ols_clustered(X, y, cluster_ids):
    """OLS with cluster-robust standard errors (CR1)"""
    n, k = X.shape
    # Beta
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    
    # R2
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean())**2)
    
    # Cluster-robust variance (Cameron & Miller, 2015)
    clusters = np.unique(cluster_ids)
    G = len(clusters)
    meat = np.zeros((k, k))
    for g in clusters:
        idx = cluster_ids == g
        Xg = X[idx]
        eg = resid[idx]
        score_g = Xg.T @ eg  # k x 1
        meat += np.outer(score_g, score_g)
    
    # Small sample correction
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cluster = correction * XtX_inv @ meat @ XtX_inv
    se_cluster = np.sqrt(np.diag(V_cluster))
    
    # t-stats and p-values (use G-1 df for cluster)
    t_stat = beta / se_cluster
    p_vals = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stat), df=G - 1))
    
    return beta, se_cluster, t_stat, p_vals, r2, n, G

# ===========================================================
# 5. Run regressions
# ===========================================================
print('\n' + '='*70)
print('Fixed Effects Regression: Y_it = b1*NDVI + b2*VPI + b3*NDVI×VPI + γ_t')
print('Time FE absorbed via Frisch-Waugh demeaning')
print('Standard errors clustered by grid_id')
print('='*70)

targets = {
    'Heat_Anomaly': 'heat_anom_dm',
    'O3_Anomaly': 'o3_anom_dm',
    'CEI': 'CEI_dm',
}

var_names = ['NDVI', 'VPI', 'NDVI×VPI']
cluster_ids = panel['grid_id'].values

all_results = []

for target_label, target_col in targets.items():
    y = panel[target_col].values
    X = panel[['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm']].values
    
    beta, se, t_stat, p_vals, r2, n, G = ols_clustered(X, y, cluster_ids)
    
    print('\n--- {} ---'.format(target_label))
    print('N={:,}, Clusters(grids)={:,}, Time periods={}, R2(within)={:.4f}'.format(
        n, G, n_time, r2))
    print('{:15s} {:>10s} {:>12s} {:>10s} {:>8s}'.format(
        'Variable', 'Coef', 'Cluster SE', 'p-value', 'Sig'))
    print('-'*60)
    
    for i, vn in enumerate(var_names):
        sig = '***' if p_vals[i] < 0.001 else ('**' if p_vals[i] < 0.01 else ('*' if p_vals[i] < 0.05 else ''))
        print('{:15s} {:10.4f} {:12.4f} {:10.4f} {:>8s}'.format(
            vn, beta[i], se[i], p_vals[i], sig))
        all_results.append({
            'Target': target_label, 'Variable': vn,
            'Coef': beta[i], 'SE': se[i], 'p': p_vals[i],
        })

# ===========================================================
# 6. Additional: run separately for 4 typologies
# ===========================================================
print('\n\n' + '='*70)
print('Heterogeneity: NDVI effect by VPI tercile (Time FE, clustered SE)')
print('='*70)

# VPI terciles
vpi_terciles = grid_static['vpi_z'].quantile([0.33, 0.67]).values
panel['vpi_group'] = pd.cut(panel['vpi_z'],
                            bins=[-np.inf, vpi_terciles[0], vpi_terciles[1], np.inf],
                            labels=['Low VPI', 'Mid VPI', 'High VPI'])

for group in ['Low VPI', 'Mid VPI', 'High VPI']:
    sub = panel[panel['vpi_group'] == group]
    y = sub['heat_anom_dm'].values
    X = sub[['ndvi_z_dm']].values
    cids = sub['grid_id'].values
    
    beta, se, t_stat, p_vals, r2, n, G = ols_clustered(X, y, cids)
    sig = '***' if p_vals[0] < 0.001 else ('**' if p_vals[0] < 0.01 else ('*' if p_vals[0] < 0.05 else ''))
    
    # Also O3
    y_o3 = sub['o3_anom_dm'].values
    b_o3, se_o3, _, p_o3, _, _, _ = ols_clustered(X, y_o3, cids)
    sig_o3 = '***' if p_o3[0] < 0.001 else ('**' if p_o3[0] < 0.01 else ('*' if p_o3[0] < 0.05 else ''))
    
    # CEI
    y_cei = sub['CEI_dm'].values
    b_cei, se_cei, _, p_cei, _, _, _ = ols_clustered(X, y_cei, cids)
    sig_cei = '***' if p_cei[0] < 0.001 else ('**' if p_cei[0] < 0.01 else ('*' if p_cei[0] < 0.05 else ''))
    
    print('{:10s} (N={:>8,}, G={:>5,}): Heat b={:6.3f}{:3s}  O3 b={:6.3f}{:3s}  CEI b={:6.4f}{:3s}'.format(
        group, n, G, beta[0], sig, b_o3[0], sig_o3, b_cei[0], sig_cei))

print('\nDone.')
