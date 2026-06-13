# -*- coding: utf-8 -*-
"""
Robustness checks for Nanning green paradox study.
1) Time fixed-effect regressions with grid-clustered standard errors.
2) Alternative CEI metrics: minimum percentile and z-score interaction.
3) Bootstrap confidence intervals for ML-based NDVI marginal effects by typology.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 8
matplotlib.rcParams['ytick.labelsize'] = 8
matplotlib.rcParams['legend.fontsize'] = 8

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT_FIG = f'{BASE}/data/figures'
OUT_PANEL = f'{BASE}/data/panel'
RANDOM_STATE = 42

print('=' * 80)
print('Nanning robustness checks')
print('=' * 80)

# ===========================================================
# 1. Load and prepare panel data
# ===========================================================
print('\nStep 1: Load panel, typology, morphology and CLCD data')
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
typology = pd.read_csv(f'{BASE}/data/panel/nanning_grid_typology.csv')
morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
clcd = pd.read_csv(f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv')

panel = panel.merge(typology, on='grid_id', how='inner')
panel = panel.merge(morph[['grid_id', 'vpi', 'bh_mean', 'bh_std', 'road_density', 'bcr_osm']],
                    on='grid_id', how='left')
panel = panel.merge(clcd[['grid_id', 'frac_forest', 'frac_impervious',
                          'frac_water', 'shannon_diversity']],
                    on='grid_id', how='left')
for c in ['frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']:
    panel[c] = panel[c].fillna(0)

panel = panel.dropna(subset=['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean'])
panel['CEI_min'] = panel[['t2m_pctl', 'o3_pctl']].min(axis=1)
panel[['grid_id', 'date', 'hour', 'time_id', 'heat_anom', 'o3_anom', 'CEI',
       'CEI_min']].to_csv(f'{OUT_PANEL}/nanning_panel_cei_robustness_metrics.csv', index=False)
print(f'  Panel rows: {len(panel):,}, grids: {panel.grid_id.nunique():,}, time slots: {panel.time_id.nunique():,}')
print('  Added CEI_min')

features = ['ndvi', 'vpi', 'bh_mean', 'bh_std', 'bcr_osm',
            'frac_forest', 'frac_impervious', 'frac_water',
            'road_density', 'shannon_diversity']
feature_labels = ['NDVI', 'VPI', 'Building Height', 'Height Variation', 'BCR (OSM)',
                  'Forest Fraction', 'Impervious Fraction', 'Water Fraction',
                  'Road Density', 'Shannon Diversity']

targets_primary = {'heat_anom': 'Heat Anomaly', 'o3_anom': 'O$_3$ Anomaly', 'CEI': 'CEI'}
targets_all = {'heat_anom': 'Heat Anomaly', 'o3_anom': 'O$_3$ Anomaly',
               'CEI': 'CEI', 'CEI_min': 'CEI-min'}

type_labels = {1: 'I: Open Ventilated', 2: 'II: Ventilated Dense',
               3: 'III: Blocked Sparse', 4: 'IV: Compact Urban Core'}
short_type_labels = {1: 'I\nOpen\nVentilated', 2: 'II\nVentilated\nDense',
                     3: 'III\nBlocked\nSparse', 4: 'IV\nCompact\nUrban'}
type_colors = {1: '#2ca02c', 2: '#1f77b4', 3: '#ff7f0e', 4: '#d62728'}

# ===========================================================
# 2. Time fixed-effect regression with cluster SE
# ===========================================================
print('\nStep 2: Time fixed-effect regressions')

# Static grid-level regressors
static = panel.groupby('grid_id').agg(
    ndvi=('ndvi', 'first'), vpi=('vpi', 'first'), typology=('typology', 'first'),
    bh_mean=('bh_mean', 'first'), bh_std=('bh_std', 'first'), bcr_osm=('bcr_osm', 'first'),
    frac_forest=('frac_forest', 'first'), frac_impervious=('frac_impervious', 'first'),
    frac_water=('frac_water', 'first'), road_density=('road_density', 'first'),
    shannon_diversity=('shannon_diversity', 'first')
).reset_index()
static['ndvi_c'] = static['ndvi'] - static['ndvi'].mean()
static['vpi_c'] = static['vpi'] - static['vpi'].mean()
static['ndvi_x_vpi'] = static['ndvi_c'] * static['vpi_c']

fe_vars = ['ndvi_c', 'vpi_c', 'ndvi_x_vpi', 'bh_mean', 'bh_std', 'bcr_osm',
           'frac_forest', 'frac_impervious', 'frac_water', 'road_density', 'shannon_diversity']
fe_labels = {'ndvi_c': 'NDVI', 'vpi_c': 'VPI', 'ndvi_x_vpi': 'NDVI×VPI'}

# Residualize static X against time fixed effects. Because X is static and the panel is balanced,
# this is equivalent to centering X by the sample mean.
X_grid = static[fe_vars].values.astype(float)
X_center = X_grid - X_grid.mean(axis=0, keepdims=True)
grid_to_row = dict(zip(static['grid_id'].values, np.arange(len(static))))
row_idx = panel['grid_id'].map(grid_to_row).values
Xc_obs = X_center[row_idx]
T_i = panel.groupby('grid_id').size().reindex(static['grid_id']).values.astype(float)
XtX = np.einsum('i,ij,ik->jk', T_i, X_center, X_center)
XtX_inv = np.linalg.pinv(XtX)

fe_results = []
for yvar, ylabel in targets_all.items():
    y = panel[yvar].values.astype(float)
    y_time_mean = panel.groupby('time_id')[yvar].transform('mean').values.astype(float)
    y_res = y - y_time_mean
    sum_y_res = pd.DataFrame({'grid_id': panel['grid_id'].values, 'y_res': y_res}).groupby('grid_id')['y_res'].sum().reindex(static['grid_id']).values
    Xty = X_center.T @ sum_y_res
    beta = XtX_inv @ Xty
    e_sum = sum_y_res - T_i * (X_center @ beta)
    meat = np.einsum('i,ij,ik->jk', e_sum ** 2, X_center, X_center)
    G = len(static)
    k = len(fe_vars)
    n = len(panel)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    tvals = beta / se
    pvals = 2 * stats.t.sf(np.abs(tvals), df=G - 1)
    y_hat_res = Xc_obs @ beta
    r2 = 1 - np.sum((y_res - y_hat_res) ** 2) / np.sum((y_res - y_res.mean()) ** 2)
    for var, b, s, tv, pv in zip(fe_vars, beta, se, tvals, pvals):
        sig = '***' if pv < 0.01 else '**' if pv < 0.05 else '*' if pv < 0.1 else ''
        fe_results.append({'target': ylabel, 'variable': var, 'variable_label': fe_labels.get(var, var),
                           'coef': b, 'se': s, 't': tv, 'p': pv,
                           'ci_low': b - 1.96 * s, 'ci_high': b + 1.96 * s,
                           'r2_time_fe': r2, 'n_obs': n, 'n_grids': G, 'sig': sig})
    print(f'  {ylabel:15s}: R2(time FE residual)={r2:.3f}, NDVI={beta[0]:.4f}, NDVI×VPI={beta[2]:.4f}')

fe_df = pd.DataFrame(fe_results)
fe_df.to_csv(f'{OUT_PANEL}/nanning_time_fe_robustness_results.csv', index=False, encoding='utf-8-sig')
print('  Saved: nanning_time_fe_robustness_results.csv')

# FE coefficient figure: NDVI and NDVI x VPI
plot_vars = ['ndvi_c', 'ndvi_x_vpi']
fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.8), sharey=False)
for ax, pv in zip(axes, plot_vars):
    sub = fe_df[fe_df['variable'] == pv].copy()
    x = np.arange(len(sub))
    ax.errorbar(x, sub['coef'], yerr=1.96 * sub['se'], fmt='o', color='#4C72B0',
                ecolor='black', elinewidth=0.8, capsize=3, markersize=4)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(sub['target'], rotation=30, ha='right')
    ax.set_ylabel('Coefficient')
    ax.set_title(fe_labels[pv], fontweight='bold')
    ax.grid(axis='y', alpha=0.25, linewidth=0.5)
    for i, row in enumerate(sub.itertuples()):
        if row.sig:
            yy = row.ci_high if row.coef >= 0 else row.ci_low
            va = 'bottom' if row.coef >= 0 else 'top'
            ax.text(i, yy, row.sig, ha='center', va=va, fontsize=8, fontweight='bold')
plt.tight_layout(w_pad=1.0)
fig.savefig(f'{OUT_FIG}/nanning_time_fe_robustness.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT_FIG}/nanning_time_fe_robustness.tif', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: nanning_time_fe_robustness.png/tif')

# ===========================================================
# 3. Alternative CEI metrics with ML CV and NDVI marginal effects
# ===========================================================
print('\nStep 3: Alternative CEI robustness with ML')
gm = panel.groupby('grid_id').agg(
    heat_anom=('heat_anom', 'mean'), o3_anom=('o3_anom', 'mean'),
    CEI=('CEI', 'mean'), CEI_min=('CEI_min', 'mean'),
    typology=('typology', 'first'), ndvi=('ndvi', 'first'), vpi=('vpi', 'first'),
    bh_mean=('bh_mean', 'first'), bh_std=('bh_std', 'first'), bcr_osm=('bcr_osm', 'first'),
    frac_forest=('frac_forest', 'first'), frac_impervious=('frac_impervious', 'first'),
    frac_water=('frac_water', 'first'), road_density=('road_density', 'first'),
    shannon_diversity=('shannon_diversity', 'first')
).reset_index().dropna()

gm.to_csv(f'{OUT_PANEL}/nanning_grid_robustness_dataset.csv', index=False)
X = gm[features].values.astype(float)
ndvi_idx = features.index('ndvi')
ndvi_min, ndvi_max = gm['ndvi'].min(), gm['ndvi'].max()
delta = 0.01

cei_targets = {'CEI': 'CEI', 'CEI_min': 'CEI-min'}
cei_results = []
for yvar, ylabel in cei_targets.items():
    y = gm[yvar].values.astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    r2s, rmses = [], []
    for tr, te in kf.split(X):
        model = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                          subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
    final_model = GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                            subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE)
    final_model.fit(X, y)
    X_plus = X.copy()
    X_plus[:, ndvi_idx] = np.clip(X_plus[:, ndvi_idx] + delta, ndvi_min, ndvi_max)
    me = (final_model.predict(X_plus) - final_model.predict(X)) / delta
    for typ in [1, 2, 3, 4]:
        mask = gm['typology'].values == typ
        vals = me[mask]
        mean = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(mask.sum())
        cei_results.append({'target': ylabel, 'typology': typ, 'typology_label': type_labels[typ],
                            'mean_marginal_effect': mean, 'se': se,
                            'ci_low': mean - 1.96 * se, 'ci_high': mean + 1.96 * se,
                            'cv_r2_mean': np.mean(r2s), 'cv_r2_std': np.std(r2s),
                            'cv_rmse_mean': np.mean(rmses), 'n': int(mask.sum())})
    print(f'  {ylabel:7s}: CV R2={np.mean(r2s):.3f}±{np.std(r2s):.3f}, RMSE={np.mean(rmses):.4f}')

cei_df = pd.DataFrame(cei_results)
cei_df.to_csv(f'{OUT_PANEL}/nanning_cei_robustness_ml_results.csv', index=False, encoding='utf-8-sig')
print('  Saved: nanning_cei_robustness_ml_results.csv')

fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.7), sharey=False)
for ax, ylabel in zip(axes, ['CEI', 'CEI-min']):
    sub = cei_df[cei_df['target'] == ylabel].sort_values('typology')
    x = np.arange(4)
    means = sub['mean_marginal_effect'].values
    yerr = np.vstack([means - sub['ci_low'].values, sub['ci_high'].values - means])
    ax.bar(x, means, yerr=yerr, color=[type_colors[i] for i in sub['typology']],
           alpha=0.85, capsize=3, edgecolor='white', linewidth=0.4)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([short_type_labels[i] for i in sub['typology']], fontsize=7)
    ax.set_title(f'{ylabel}\nR²={sub.cv_r2_mean.iloc[0]:.3f}', fontweight='bold')
    ax.set_ylabel('ML Marginal Effect of NDVI')
    ax.grid(axis='y', alpha=0.25, linewidth=0.5)
plt.tight_layout(w_pad=1.0)
fig.savefig(f'{OUT_FIG}/nanning_cei_robustness_ml.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT_FIG}/nanning_cei_robustness_ml.tif', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: nanning_cei_robustness_ml.png/tif')

# ===========================================================
# 4. Bootstrap ML marginal effects for primary outcomes
# ===========================================================
print('\nStep 4: Bootstrap ML marginal effects by typology')
B = 100
rng = np.random.default_rng(RANDOM_STATE)
models_primary = {
    'heat_anom': lambda seed: GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                                        subsample=0.8, min_samples_leaf=10, random_state=seed),
    'o3_anom': lambda seed: lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                               subsample=0.8, colsample_bytree=0.8,
                                               random_state=seed, verbose=-1),
    'CEI': lambda seed: GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                                  subsample=0.8, min_samples_leaf=10, random_state=seed),
}

boot_rows = []
N = len(gm)
for yvar, ylabel in targets_primary.items():
    y = gm[yvar].values.astype(float)
    for b in range(B):
        boot_idx = rng.integers(0, N, size=N)
        model = models_primary[yvar](RANDOM_STATE + b)
        model.fit(X[boot_idx], y[boot_idx])
        X_plus = X.copy()
        X_plus[:, ndvi_idx] = np.clip(X_plus[:, ndvi_idx] + delta, ndvi_min, ndvi_max)
        me = (model.predict(X_plus) - model.predict(X)) / delta
        for typ in [1, 2, 3, 4]:
            mask = gm['typology'].values == typ
            boot_rows.append({'target': ylabel, 'typology': typ, 'bootstrap': b,
                              'mean_marginal_effect': me[mask].mean()})
    print(f'  {ylabel}: {B} bootstrap models completed')

boot_raw = pd.DataFrame(boot_rows)
boot_raw.to_csv(f'{OUT_PANEL}/nanning_ml_ndvi_marginal_effects_bootstrap_raw.csv', index=False)
boot_summary = boot_raw.groupby(['target', 'typology']).agg(
    mean_marginal_effect=('mean_marginal_effect', 'mean'),
    ci_low=('mean_marginal_effect', lambda x: np.percentile(x, 2.5)),
    ci_high=('mean_marginal_effect', lambda x: np.percentile(x, 97.5)),
    sd=('mean_marginal_effect', 'std')
).reset_index()
boot_summary['typology_label'] = boot_summary['typology'].map(type_labels)
boot_summary['sig'] = np.where((boot_summary['ci_low'] > 0) | (boot_summary['ci_high'] < 0), '***', '')
boot_summary.to_csv(f'{OUT_PANEL}/nanning_ml_ndvi_marginal_effects_bootstrap_summary.csv',
                    index=False, encoding='utf-8-sig')
print('  Saved bootstrap raw and summary tables')

fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.7), sharey=False)
plot_titles = {'Heat Anomaly': 'Heat Anomaly', 'O$_3$ Anomaly': 'O₃ Anomaly', 'CEI': 'CEI'}
for ax, ylabel in zip(axes, list(targets_primary.values())):
    sub = boot_summary[boot_summary['target'] == ylabel].sort_values('typology')
    x = np.arange(4)
    means = sub['mean_marginal_effect'].values
    yerr = np.vstack([means - sub['ci_low'].values, sub['ci_high'].values - means])
    ax.bar(x, means, yerr=yerr, color=[type_colors[i] for i in sub['typology']],
           alpha=0.85, capsize=3, edgecolor='white', linewidth=0.4)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([short_type_labels[i] for i in sub['typology']], fontsize=7)
    ax.set_title(plot_titles[ylabel], fontweight='bold')
    ax.set_ylabel('Bootstrap ML Marginal Effect of NDVI')
    ax.grid(axis='y', alpha=0.25, linewidth=0.5)
    for i, row in enumerate(sub.itertuples()):
        if row.sig:
            yy = row.ci_high if row.mean_marginal_effect >= 0 else row.ci_low
            va = 'bottom' if row.mean_marginal_effect >= 0 else 'top'
            ax.text(i, yy, '***', ha='center', va=va, fontsize=8, fontweight='bold')
plt.tight_layout(w_pad=1.0)
fig.savefig(f'{OUT_FIG}/nanning_ml_ndvi_marginal_effects_bootstrap.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT_FIG}/nanning_ml_ndvi_marginal_effects_bootstrap.tif', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: nanning_ml_ndvi_marginal_effects_bootstrap.png/tif')

print('\n' + '=' * 80)
print('DONE')
print('=' * 80)
