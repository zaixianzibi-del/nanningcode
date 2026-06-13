# -*- coding: utf-8 -*-
"""
Fixed-effects regression: Time FE (demeaning) + clustered SE (by grid_id)
Y_it = alpha_t + b1*NDVI + b2*VPI_hourly + b3*NDVI*VPI_hourly + controls + eps_it
DV: Heat_Anomaly, O3_Anomaly, CEI

Implementation: manual time-demeaning + OLS + clustered SE (no statsmodels needed)
"""
import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'


def ols_clustered(y, X, cluster_ids):
    """OLS with clustered standard errors."""
    n, k = X.shape
    # OLS
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Clustered SE (Cameron & Miller)
    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    meat = np.zeros((k, k))
    for g in unique_clusters:
        mask = cluster_ids == g
        Xg = X[mask]
        eg = resid[mask]
        score_g = Xg.T @ eg  # k x 1
        meat += np.outer(score_g, score_g)

    # Small sample correction: G/(G-1) * (n-1)/(n-k)
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))

    # t-stat and p-value (using G-1 df)
    t_stat = beta / se
    p_val = 2 * stats.t.sf(np.abs(t_stat), df=G - 1)

    # R-squared
    tss = np.sum((y - y.mean())**2)
    rss = np.sum(resid**2)
    r2 = 1 - rss / tss

    return {
        'beta': beta, 'se': se, 't': t_stat, 'pval': p_val,
        'r2': r2, 'n': n, 'k': k, 'G': G, 'resid': resid
    }


# ===== Load =====
print('='*70)
print('Loading hourly panel...')
print('='*70)
panel = pd.read_csv(f'{BASE}/data/panel/shanghai_hourly_panel_full.csv')

# Controls from static data
static = pd.read_csv(f'{BASE}/data/panel/shanghai_grid_cross_section_clean.csv')
ctrl_cols = ['Building_Height_Mean', 'Impervious_Frac', 'Water_Frac', 'GCR_local_mean']
panel = panel.merge(static[['grid_id'] + ctrl_cols], on='grid_id', how='left')

# Drop NaN
all_vars = ['Heat_Anomaly', 'O3_Anomaly', 'CEI', 'NDVI_Mean', 'VPI_hourly',
            'Building_Density'] + ctrl_cols
panel = panel.dropna(subset=all_vars)
n_grids = panel['grid_id'].nunique()
n_times = panel['time_id'].nunique()
print('  Panel: {:,} rows, {} grids, {} time slots'.format(len(panel), n_grids, n_times))

# ===== Standardize =====
print('\nStandardizing variables...')
panel['ndvi_z'] = (panel['NDVI_Mean'] - panel['NDVI_Mean'].mean()) / panel['NDVI_Mean'].std()
panel['vpi_z'] = (panel['VPI_hourly'] - panel['VPI_hourly'].mean()) / panel['VPI_hourly'].std()
panel['ndvi_x_vpi'] = panel['ndvi_z'] * panel['vpi_z']

for c in ctrl_cols + ['Building_Density']:
    panel[c + '_z'] = (panel[c] - panel[c].mean()) / panel[c].std()

# ===== Time demeaning (absorb time FE) =====
print('Time-demeaning (absorb time FE)...')
x_cols = ['ndvi_z', 'vpi_z', 'ndvi_x_vpi',
           'Building_Density_z', 'Building_Height_Mean_z',
           'Impervious_Frac_z', 'Water_Frac_z', 'GCR_local_mean_z']
targets = ['Heat_Anomaly', 'O3_Anomaly', 'CEI']

dm_cols = x_cols + targets
time_means = panel.groupby('time_id')[dm_cols].transform('mean')
for c in dm_cols:
    panel[c + '_dm'] = panel[c] - time_means[c]

# ===== Run regressions =====
x_dm = [c + '_dm' for c in x_cols]
cluster_ids = panel['grid_id'].values

results = {}
for y_var in targets:
    print('\n' + '='*70)
    print('Model: {} ~ Time FE + X (clustered SE by grid)'.format(y_var))
    print('='*70)

    y = panel[y_var + '_dm'].values
    X = panel[x_dm].values

    res = ols_clustered(y, X, cluster_ids)
    results[y_var] = res

    print('{:25s} {:>10s} {:>10s} {:>8s} {:>6s}'.format(
        'Variable', 'Coef', 'Std.Err', 't', 'Sig'))
    print('-'*65)
    for i, var in enumerate(x_cols):
        stars = '***' if res['pval'][i] < 0.001 else '**' if res['pval'][i] < 0.01 else '*' if res['pval'][i] < 0.05 else ''
        print('{:25s} {:>10.4f} {:>10.4f} {:>8.2f} {:>6s}'.format(
            var, res['beta'][i], res['se'][i], res['t'][i], stars))
    print('-'*65)
    print('  R2 (within): {:.4f}'.format(res['r2']))
    print('  N = {:,}, Clusters (grids) = {}'.format(res['n'], res['G']))

# ===== Summary table =====
print('\n\n' + '='*70)
print('SUMMARY: Standardized Coefficients (Time FE, Clustered SE by grid)')
print('='*70)
print('{:25s} {:>14s} {:>14s} {:>14s}'.format('', 'Heat_Anomaly', 'O3_Anomaly', 'CEI'))
print('-'*70)

for i, var in enumerate(x_cols):
    row = '{:25s}'.format(var)
    for y_var in targets:
        res = results[y_var]
        coef = res['beta'][i]
        pval = res['pval'][i]
        stars = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
        row += ' {:>10.4f}{:3s}'.format(coef, stars)
    print(row)

print('-'*70)
row_r2 = '{:25s}'.format('R2 (within)')
for y_var in targets:
    row_r2 += ' {:>13.4f}'.format(results[y_var]['r2'])
print(row_r2)
row_n = '{:25s}'.format('N')
for y_var in targets:
    row_n += ' {:>13,}'.format(results[y_var]['n'])
print(row_n)

print('\n*** p<0.001, ** p<0.01, * p<0.05')
print('SE clustered by grid_id ({} clusters)'.format(results[targets[0]]['G']))
print('\nDone.')
