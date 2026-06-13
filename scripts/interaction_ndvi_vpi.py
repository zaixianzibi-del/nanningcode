# -*- coding: utf-8 -*-
"""
Interaction effects: NDVI × VPI on Heat_Anomaly, O3_Anomaly, CEI
Methods: 1) Regression with interaction term, 2) SHAP interaction plots
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import shap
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

# ===========================================================
# 1. Load data
# ===========================================================
df = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')

feature_cols = [
    'NDVI_Mean', 'NDVI_Std', 'High_NDVI_Frac',
    'Major_Road_Density', 'Minor_Road_Density', 'Dist_to_Arterial', 'Traffic_POI_Density',
    'Building_Height_Mean', 'Building_Height_Std', 'Building_Height_Max',
    'VPI', 'Impervious_Frac', 'Water_Frac',
]

df_model = df.dropna(subset=feature_cols + ['Heat_Anomaly', 'O3_Anomaly', 'CEI']).copy()

targets = {
    'Heat_Anomaly': df_model['Heat_Anomaly'].values,
    'O3_Anomaly': df_model['O3_Anomaly'].values,
    'CEI': df_model['CEI'].values,
}

# ===========================================================
# 2. OLS with interaction term: Y = b0 + b1*NDVI + b2*VPI + b3*NDVI*VPI + controls
# ===========================================================
print('='*60)
print('OLS Regression with NDVI x VPI Interaction')
print('='*60)

from scipy import stats as scipy_stats

# Standardize for comparable coefficients
scaler = StandardScaler()
X_std = pd.DataFrame(scaler.fit_transform(df_model[feature_cols]),
                     columns=feature_cols, index=df_model.index)

# Add interaction term
X_std['NDVI_x_VPI'] = X_std['NDVI_Mean'] * X_std['VPI']
all_vars = list(X_std.columns)

for target_name, y in targets.items():
    X_mat = np.column_stack([np.ones(len(y)), X_std.values])
    # OLS: beta = (X'X)^-1 X'y
    beta = np.linalg.lstsq(X_mat, y, rcond=None)[0]
    y_pred = X_mat @ beta
    resid = y - y_pred
    n, p = X_mat.shape
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean())**2)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    # Standard errors
    mse = np.sum(resid**2) / (n - p)
    var_beta = mse * np.linalg.inv(X_mat.T @ X_mat)
    se = np.sqrt(np.diag(var_beta))
    t_stat = beta / se
    p_vals = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stat), df=n-p))
    
    print('\n--- {} ---'.format(target_name))
    print('R2={:.4f}, Adj.R2={:.4f}, N={}'.format(r2, adj_r2, n))
    print('{:20s} {:>8s} {:>8s} {:>8s}'.format('Variable', 'Coef', 'Std.Err', 'p-value'))
    print('-'*50)
    for var in ['NDVI_Mean', 'VPI', 'NDVI_x_VPI']:
        vi = all_vars.index(var) + 1  # +1 for intercept
        coef = beta[vi]
        pval = p_vals[vi]
        sig = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else ''))
        print('{:20s} {:8.4f} {:8.4f} {:8.4f} {}'.format(var, coef, se[vi], pval, sig))

# ===========================================================
# 3. SHAP Interaction Values (XGBoost)
# ===========================================================
print('\n' + '='*60)
print('SHAP Interaction Values (XGBoost)')
print('='*60)

X_array = df_model[feature_cols].values
ndvi_idx = feature_cols.index('NDVI_Mean')
vpi_idx = feature_cols.index('VPI')

shap_interact_dict = {}

for target_name, y in targets.items():
    model = xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              reg_alpha=0.1, reg_lambda=1.0,
                              random_state=42, verbosity=0)
    model.fit(X_array, y)
    
    explainer = shap.TreeExplainer(model)
    shap_interaction = explainer.shap_interaction_values(X_array)
    
    # NDVI x VPI interaction
    interact_ndvi_vpi = shap_interaction[:, ndvi_idx, vpi_idx]
    print('\n{}: NDVI x VPI SHAP interaction'.format(target_name))
    print('  Mean: {:.4f}, Std: {:.4f}'.format(interact_ndvi_vpi.mean(), interact_ndvi_vpi.std()))
    print('  Range: [{:.4f}, {:.4f}]'.format(interact_ndvi_vpi.min(), interact_ndvi_vpi.max()))
    
    shap_interact_dict[target_name] = {
        'values': shap_interaction,
        'ndvi_vpi': interact_ndvi_vpi,
    }

# ===========================================================
# 4. Figure: 2x3 panels
# ===========================================================
fig, axes = plt.subplots(2, 3, figsize=(7.08, 5.5))

target_list = ['Heat_Anomaly', 'O3_Anomaly', 'CEI']
ndvi_vals = df_model['NDVI_Mean'].values
vpi_vals = df_model['VPI'].values

# --- Row 1: Marginal effect of NDVI at different VPI levels ---
for idx, target_name in enumerate(target_list):
    ax = axes[0, idx]
    y = targets[target_name]
    
    # Bin VPI into 3 groups
    vpi_terciles = np.percentile(vpi_vals, [33, 67])
    low_mask = vpi_vals <= vpi_terciles[0]
    mid_mask = (vpi_vals > vpi_terciles[0]) & (vpi_vals <= vpi_terciles[1])
    high_mask = vpi_vals > vpi_terciles[1]
    
    labels = ['Low VPI', 'Mid VPI', 'High VPI']
    colors = ['#D62728', '#888888', '#1F77B4']
    masks = [low_mask, mid_mask, high_mask]
    
    for mask, label, color in zip(masks, labels, colors):
        x_sub = ndvi_vals[mask]
        y_sub = y[mask]
        # LOESS-like: bin and average
        bins = np.linspace(x_sub.min(), x_sub.max(), 8)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_means = []
        for b_start, b_end in zip(bins[:-1], bins[1:]):
            in_bin = (x_sub >= b_start) & (x_sub < b_end)
            if in_bin.sum() > 3:
                bin_means.append(y_sub[in_bin].mean())
            else:
                bin_means.append(np.nan)
        ax.plot(bin_centers, bin_means, 'o-', color=color, label=label,
                markersize=3, linewidth=1.5, alpha=0.85)
    
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_xlabel('NDVI_Mean')
    ax.set_ylabel(target_name)
    ax.set_title('({}){}'.format(chr(97+idx), target_name), fontweight='bold')
    ax.legend(loc='best', fontsize=7)

# --- Row 2: SHAP interaction heatmap ---
for idx, target_name in enumerate(target_list):
    ax = axes[1, idx]
    
    interact_vals = shap_interact_dict[target_name]['ndvi_vpi']
    
    sc = ax.scatter(ndvi_vals, vpi_vals, c=interact_vals, cmap='RdBu_r',
                    s=8, alpha=0.7, edgecolors='none', rasterized=True,
                    vmin=-np.percentile(np.abs(interact_vals), 95),
                    vmax=np.percentile(np.abs(interact_vals), 95))
    ax.set_xlabel('NDVI_Mean')
    ax.set_ylabel('VPI (m/s)')
    ax.set_title('({}) SHAP Interaction'.format(chr(100+idx)), fontweight='bold')
    
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, aspect=20, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label('NDVI×VPI\ninteraction', fontsize=7)

plt.tight_layout(pad=0.8)
out = r'E:\南宁市街区尺度绿色悖论\data\figures\interaction_ndvi_vpi.png'
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print('\nFigure saved: {}'.format(out))
