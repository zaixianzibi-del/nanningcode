# -*- coding: utf-8 -*-
"""
SHAP dependence plot: NDVI_Mean effect on O3_Anomaly (XGBoost)
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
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

# --- Load data ---
df = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')
id_cols = ['grid_id', 'lon', 'lat', 'frac_inside']
target_related = ['LST_Mean', 'Heat_Anomaly', 'O3_Mean', 'O3_Anomaly', 'CEI']
feature_cols = [c for c in df.columns if c not in id_cols + target_related]

df_model = df.dropna(subset=feature_cols + ['O3_Anomaly']).copy()
X = df_model[feature_cols].values
y = df_model['O3_Anomaly'].values
feature_names = feature_cols

# --- Train XGBoost (best model for O3_Anomaly) ---
model = xgb.XGBRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    random_state=42, verbosity=0)
model.fit(X, y)

# --- SHAP ---
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

X_df = pd.DataFrame(X, columns=feature_names)
ndvi_idx = feature_names.index('NDVI_Mean')

# --- Figure: 2 panels ---
fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.0))

# (a) SHAP beeswarm (all features)
ax = axes[0]
mean_abs = np.abs(shap_values).mean(axis=0)
sort_idx = np.argsort(mean_abs)  # ascending
top_n = 12
sort_idx = sort_idx[-top_n:]

for rank, fi in enumerate(sort_idx):
    vals = shap_values[:, fi]
    feat_vals = X[:, fi]
    fmin, fmax = feat_vals.min(), feat_vals.max()
    if fmax > fmin:
        feat_norm = (feat_vals - fmin) / (fmax - fmin)
    else:
        feat_norm = np.zeros_like(feat_vals)
    
    jitter = np.random.normal(0, 0.15, len(vals))
    colors = plt.cm.RdBu_r(feat_norm)
    ax.scatter(vals, rank + jitter, c=colors, s=2, alpha=0.5, rasterized=True)

ax.set_yticks(range(top_n))
ax.set_yticklabels([feature_names[i] for i in sort_idx])
ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_xlabel('SHAP value (impact on O3_Anomaly)')
ax.set_title('(a) SHAP Summary', fontweight='bold')

# Colorbar
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, shrink=0.6, aspect=25, pad=0.02)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(['Low', 'High'])
cbar.ax.tick_params(labelsize=7)
cbar.set_label('Feature value', fontsize=8)

# (b) SHAP dependence: NDVI_Mean colored by VPI
ax = axes[1]
ndvi_shap = shap_values[:, ndvi_idx]
ndvi_vals = X[:, ndvi_idx]

# Color by VPI
vpi_idx = feature_names.index('VPI')
vpi_vals = X[:, vpi_idx]

sc = ax.scatter(ndvi_vals, ndvi_shap, c=vpi_vals, cmap='coolwarm',
                s=12, alpha=0.7, edgecolors='none', rasterized=True)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_xlabel('NDVI_Mean')
ax.set_ylabel('SHAP value (impact on O3_Anomaly)')
ax.set_title('(b) NDVI Dependence (colored by VPI)', fontweight='bold')

cbar2 = fig.colorbar(sc, ax=ax, shrink=0.6, aspect=25, pad=0.02)
cbar2.set_label('VPI', fontsize=8)
cbar2.ax.tick_params(labelsize=7)

# Trend line
z = np.polyfit(ndvi_vals, ndvi_shap, 2)
x_smooth = np.linspace(ndvi_vals.min(), ndvi_vals.max(), 100)
ax.plot(x_smooth, np.polyval(z, x_smooth), 'k-', linewidth=1.5, alpha=0.8)

plt.tight_layout(pad=1.0)
out = r'E:\南宁市街区尺度绿色悖论\data\figures\shap_ndvi_o3_anomaly.png'
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
