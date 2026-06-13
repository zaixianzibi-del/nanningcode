# -*- coding: utf-8 -*-
"""
Machine Learning Model Comparison for Nanning Green Paradox.
Three dependent variables: Heat_Anomaly, O3_Anomaly, CEI
Compare: OLS, Ridge, Lasso, RF, GBR, XGBoost, LightGBM, SVR
10 VIF-screened features (CLCD + morphology + NDVI).
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
# SCI journal A4 style
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 8
matplotlib.rcParams['ytick.labelsize'] = 8
matplotlib.rcParams['legend.fontsize'] = 8

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load data
# ===========================================================
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
clcd = pd.read_csv(f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv')
panel = panel.merge(morph[['grid_id', 'vpi', 'bh_mean', 'bh_std',
                           'road_density', 'bcr_osm']], on='grid_id', how='left')
panel = panel.merge(clcd[['grid_id', 'frac_forest', 'frac_impervious',
                          'frac_water', 'shannon_diversity']], on='grid_id', how='left')
for c in ['frac_forest', 'frac_impervious', 'frac_water', 'shannon_diversity']:
    panel[c] = panel[c].fillna(0)
panel = panel.dropna(subset=['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean'])

gm = panel.groupby('grid_id').agg(
    heat_anom=('heat_anom', 'mean'), o3_anom=('o3_anom', 'mean'), CEI=('CEI', 'mean'),
    ndvi=('ndvi', 'first'), vpi=('vpi', 'first'),
    bh_mean=('bh_mean', 'first'), bh_std=('bh_std', 'first'), bcr_osm=('bcr_osm', 'first'),
    frac_forest=('frac_forest', 'first'), frac_impervious=('frac_impervious', 'first'),
    frac_water=('frac_water', 'first'), road_density=('road_density', 'first'),
    shannon_diversity=('shannon_diversity', 'first'),
).reset_index()

feature_cols = ['ndvi', 'vpi', 'bh_mean', 'bh_std', 'bcr_osm',
                'frac_forest', 'frac_impervious', 'frac_water',
                'road_density', 'shannon_diversity']
feature_names = ['NDVI', 'VPI', 'Building Height', 'Height Variation', 'BCR (OSM)',
                 'Forest Fraction', 'Impervious Fraction', 'Water Fraction',
                 'Road Density', 'Shannon Diversity']

X = gm[feature_cols].values
print(f'Grids: {len(gm)}, Features: {len(feature_cols)}')

targets = {
    'Heat Anomaly': gm['heat_anom'].values,
    'O$_3$ Anomaly': gm['o3_anom'].values,
    'CEI': gm['CEI'].values,
}

# ===========================================================
# 2. Define models
# ===========================================================
models = {
    'OLS': Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())]),
    'Ridge': Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=1.0))]),
    'Lasso': Pipeline([('scaler', StandardScaler()), ('model', Lasso(alpha=0.01, max_iter=10000))]),
    'SVR': Pipeline([('scaler', StandardScaler()), ('model', SVR(kernel='rbf', C=10, epsilon=0.1))]),
    'RF': RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                random_state=42, n_jobs=-1),
    'GBR': GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, min_samples_leaf=10, random_state=42),
    'XGBoost': xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8,
                                  random_state=42, verbosity=0),
    'LightGBM': lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    random_state=42, verbose=-1),
}

# ===========================================================
# 3. Cross-validation comparison
# ===========================================================
kf = KFold(n_splits=10, shuffle=True, random_state=42)

scoring = {
    'R2': 'r2',
    'RMSE': make_scorer(lambda y, yp: np.sqrt(mean_squared_error(y, yp)), greater_is_better=False),
    'MAE': 'neg_mean_absolute_error',
}

results = {}
best_models = {}

for target_name, y in targets.items():
    print(f'\n{"="*60}')
    print(f'Target: {target_name}')
    print(f'{"="*60}')
    print(f'y stats: mean={y.mean():.4f}, std={y.std():.4f}, range=[{y.min():.4f}, {y.max():.4f}]')
    
    target_results = []
    
    for model_name, model in models.items():
        cv_results = cross_validate(model, X, y, cv=kf, scoring=scoring, 
                                     return_train_score=True, n_jobs=-1)
        
        r2_test = cv_results['test_R2'].mean()
        r2_test_std = cv_results['test_R2'].std()
        rmse_test = -cv_results['test_RMSE'].mean()
        mae_test = -cv_results['test_MAE'].mean()
        r2_train = cv_results['train_R2'].mean()
        
        target_results.append({
            'Model': model_name,
            'R2_test': r2_test,
            'R2_test_std': r2_test_std,
            'R2_train': r2_train,
            'RMSE': rmse_test,
            'MAE': mae_test,
            'Overfit': r2_train - r2_test,
        })
        
        print(f'  {model_name:15s}  R2={r2_test:.4f}±{r2_test_std:.4f}  '
              f'RMSE={rmse_test:.4f}  MAE={mae_test:.4f}  '
              f'Train_R2={r2_train:.4f}  Overfit={r2_train-r2_test:.4f}')
    
    res_df = pd.DataFrame(target_results).sort_values('R2_test', ascending=False)
    results[target_name] = res_df
    
    # Best model
    best_name = res_df.iloc[0]['Model']
    best_models[target_name] = best_name
    print(f'\n  >>> Best model: {best_name} (R2={res_df.iloc[0]["R2_test"]:.4f})')

# ===========================================================
# 4. Train best models & SHAP for signed importance
# ===========================================================
import shap

print(f'\n{"="*60}')
print('SHAP-based Signed Feature Importance (Best Models)')
print(f'{"="*60}')

shap_signed_dict = {}   # mean SHAP (signed direction)
shap_abs_dict = {}      # mean |SHAP| (magnitude for sorting)
fitted_models = {}

for target_name, y in targets.items():
    best_name = best_models[target_name]
    model = models[best_name]
    model.fit(X, y)
    fitted_models[target_name] = (best_name, model)
    
    # Use SHAP for all models (TreeExplainer for tree, KernelExplainer for linear)
    if best_name in ['OLS', 'Ridge', 'Lasso', 'SVR']:
        # For linear models: use standardized coefficients as signed importance
        if best_name != 'SVR':
            coefs = model.named_steps['model'].coef_
            scaler = model.named_steps['scaler']
            # Standardized coef = coef (already on scaled X)
            signed_imp = coefs
        else:
            from sklearn.inspection import permutation_importance
            perm = permutation_importance(model, X, y, n_repeats=10, random_state=42)
            signed_imp = perm.importances_mean * np.sign(
                [np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    else:
        # Tree models: use SHAP
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        signed_imp = sv.mean(axis=0)  # mean SHAP value (preserves sign)
    
    abs_imp = np.abs(signed_imp)
    abs_pct = abs_imp / abs_imp.sum() * 100
    
    shap_signed_dict[target_name] = signed_imp
    shap_abs_dict[target_name] = abs_pct
    
    # Print
    imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Signed': signed_imp,
        '|Imp|%': abs_pct,
        'Direction': ['(+)' if s > 0 else '(-)' for s in signed_imp]
    }).sort_values('|Imp|%', ascending=False)
    
    print(f'\n{target_name} ({best_name}):')
    for _, row in imp_df.iterrows():
        print(f'  {row["Direction"]} {row["Feature"]:25s}  {row["|Imp|%"]:5.1f}%')

# ===========================================================
# 5. Visualization
# ===========================================================
# --- Single-column A4 layout (only model comparison) ---
fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.5))

# --- Panel (a): Model comparison bar chart ---
target_list = list(results.keys())
model_names = list(models.keys())
x_pos = np.arange(len(model_names))
width = 0.22
colors_bar = ['#4C72B0', '#DD8452', '#55A868']

for i, target_name in enumerate(target_list):
    res_df = results[target_name]
    r2_vals = [res_df[res_df['Model'] == m]['R2_test'].values[0] for m in model_names]
    r2_stds = [res_df[res_df['Model'] == m]['R2_test_std'].values[0] for m in model_names]
    bars = ax.bar(x_pos + i * width, r2_vals, width, yerr=r2_stds,
                  label=target_name, color=colors_bar[i], alpha=0.85,
                  capsize=2, edgecolor='black', linewidth=0.3)
    best_idx = np.argmax(r2_vals)
    ax.text(x_pos[best_idx] + i * width, r2_vals[best_idx] + r2_stds[best_idx] + 0.02,
            '*', ha='center', fontsize=10, fontweight='bold', color=colors_bar[i])

ax.set_xticks(x_pos + width)
ax.set_xticklabels(model_names, rotation=35, ha='right')
ax.set_ylabel('Test R² (10-fold CV)', fontsize=10, fontweight='bold')
ax.legend(loc='upper center', ncol=3, framealpha=0.0, bbox_to_anchor=(0.5, 1.08))
ax.set_ylim(0, 0.8)
ax.grid(axis='y', alpha=0.3, linewidth=0.5)

plt.tight_layout(pad=1.0)
out_fig = f'{BASE}/data/figures/nanning_ml_model_comparison'
plt.savefig(out_fig + '.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'\nFigure saved: {out_fig}.png')

# ===========================================================
# 6. Summary table
# ===========================================================
print(f'\n{"="*60}')
print('SUMMARY')
print(f'{"="*60}')
for target_name in target_list:
    best = best_models[target_name]
    r2 = results[target_name].iloc[0]['R2_test']
    rmse = results[target_name].iloc[0]['RMSE']
    print(f'{target_name:15s}  Best: {best:15s}  R2={r2:.4f}  RMSE={rmse:.4f}')

# Save results table
all_results = []
for target_name, res_df in results.items():
    res_df = res_df.copy()
    res_df['Target'] = target_name
    all_results.append(res_df)
all_results_df = pd.concat(all_results)
out_csv = f'{BASE}/data/panel/nanning_ml_model_comparison_results.csv'
all_results_df.to_csv(out_csv, index=False)
print(f'\nResults saved: {out_csv}')
