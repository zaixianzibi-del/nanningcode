# -*- coding: utf-8 -*-
"""
Final ML Model Comparison (VIF-cleaned features)
13 features, 7 models, 3 targets, signed importance via SHAP
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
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
    'VPI',
    'Impervious_Frac', 'Water_Frac',
]

target_related = ['Heat_Anomaly', 'O3_Anomaly', 'CEI']
df_model = df.dropna(subset=feature_cols + target_related).copy()
X = df_model[feature_cols].values
feature_names = feature_cols
print('Samples: {}, Features: {}'.format(len(df_model), len(feature_cols)))

targets = {
    'Heat_Anomaly': df_model['Heat_Anomaly'].values,
    'O3_Anomaly': df_model['O3_Anomaly'].values,
    'CEI': df_model['CEI'].values,
}

# ===========================================================
# 2. Models
# ===========================================================
models = {
    'OLS': Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())]),
    'Ridge': Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=1.0))]),
    'Lasso': Pipeline([('scaler', StandardScaler()), ('model', Lasso(alpha=0.01, max_iter=10000))]),
    'SVR': Pipeline([('scaler', StandardScaler()), ('model', SVR(kernel='rbf', C=10, epsilon=0.1))]),
    'Random Forest': RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=5,
                                           max_features='sqrt', random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                 random_state=42, verbosity=0),
    'LightGBM': lgb.LGBMRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                   min_child_samples=10, random_state=42, verbose=-1),
}

# ===========================================================
# 3. Cross-validation
# ===========================================================
kf = KFold(n_splits=10, shuffle=True, random_state=42)

def rmse_scorer(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

scoring = {
    'R2': 'r2',
    'RMSE': make_scorer(rmse_scorer, greater_is_better=False),
    'MAE': 'neg_mean_absolute_error',
}

results = {}
best_models = {}

for target_name, y in targets.items():
    print('\n' + '='*60)
    print('Target: {} (mean={:.4f}, std={:.4f})'.format(target_name, y.mean(), y.std()))
    print('='*60)
    
    target_results = []
    for model_name, model in models.items():
        cv = cross_validate(model, X, y, cv=kf, scoring=scoring,
                           return_train_score=True, n_jobs=-1)
        r2 = cv['test_R2'].mean()
        r2_std = cv['test_R2'].std()
        r2_train = cv['train_R2'].mean()
        rmse = -cv['test_RMSE'].mean()
        mae = -cv['test_MAE'].mean()
        
        target_results.append({
            'Model': model_name, 'R2_test': r2, 'R2_std': r2_std,
            'R2_train': r2_train, 'RMSE': rmse, 'MAE': mae,
            'Overfit': r2_train - r2,
        })
        print('  {:15s}  R2={:.4f}+/-{:.4f}  RMSE={:.4f}  Train_R2={:.4f}'.format(
            model_name, r2, r2_std, rmse, r2_train))
    
    res_df = pd.DataFrame(target_results).sort_values('R2_test', ascending=False)
    results[target_name] = res_df
    best_models[target_name] = res_df.iloc[0]['Model']
    print('\n  >>> Best: {} (R2={:.4f})'.format(res_df.iloc[0]['Model'], res_df.iloc[0]['R2_test']))

# ===========================================================
# 4. SHAP signed importance
# ===========================================================
print('\n' + '='*60)
print('SHAP Signed Importance')
print('='*60)

shap_signed_dict = {}
shap_abs_dict = {}

for target_name, y in targets.items():
    best_name = best_models[target_name]
    model = models[best_name]
    model.fit(X, y)
    
    if best_name in ['OLS', 'Ridge', 'Lasso']:
        coefs = model.named_steps['model'].coef_
        signed_imp = coefs
    elif best_name == 'SVR':
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        signed_imp = perm.importances_mean * np.sign(
            [np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        signed_imp = sv.mean(axis=0)
    
    abs_imp = np.abs(signed_imp)
    abs_pct = abs_imp / abs_imp.sum() * 100
    shap_signed_dict[target_name] = signed_imp
    shap_abs_dict[target_name] = abs_pct
    
    print('\n{} ({}):'.format(target_name, best_name))
    idx_sort = np.argsort(abs_pct)[::-1]
    for i in idx_sort:
        sign = '(+)' if signed_imp[i] > 0 else '(-)'
        print('  {} {:25s} {:5.1f}%'.format(sign, feature_names[i], abs_pct[i]))

# ===========================================================
# 5. Figure
# ===========================================================
fig, axes = plt.subplots(2, 2, figsize=(7.08, 7.0))

# (a) Model comparison
ax = axes[0, 0]
target_list = list(results.keys())
model_names_list = list(models.keys())
x_pos = np.arange(len(model_names_list))
width = 0.22
colors_bar = ['#4C72B0', '#DD8452', '#55A868']

for i, target_name in enumerate(target_list):
    res = results[target_name]
    r2_vals = [res[res['Model'] == m]['R2_test'].values[0] for m in model_names_list]
    r2_stds = [res[res['Model'] == m]['R2_std'].values[0] for m in model_names_list]
    bars = ax.bar(x_pos + i * width, r2_vals, width, yerr=r2_stds,
                  label=target_name, color=colors_bar[i], alpha=0.85,
                  capsize=2, edgecolor='black', linewidth=0.3)
    best_idx = np.argmax(r2_vals)
    ax.text(x_pos[best_idx] + i * width, r2_vals[best_idx] + r2_stds[best_idx] + 0.01,
            '*', ha='center', fontsize=10, fontweight='bold', color=colors_bar[i])

ax.set_xticks(x_pos + width)
ax.set_xticklabels(model_names_list, rotation=35, ha='right')
ax.set_ylabel('Test R² (10-fold CV)')
ax.set_title('(a) Model Comparison', fontweight='bold')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_ylim(0, 0.7)
ax.grid(axis='y', alpha=0.3, linewidth=0.5)

# (b)(c)(d) Signed importance
for idx, (target_name, panel_label) in enumerate(zip(target_list, ['(b)', '(c)', '(d)'])):
    ax = axes[(idx + 1) // 2, (idx + 1) % 2]
    
    abs_pct = shap_abs_dict[target_name]
    signed = shap_signed_dict[target_name]
    sort_idx = np.argsort(abs_pct)[::-1]
    sorted_names = [feature_names[i] for i in sort_idx]
    sorted_signed = signed[sort_idx]
    sorted_abs = abs_pct[sort_idx]
    
    bar_colors = ['#D62728' if s > 0 else '#1F77B4' for s in sorted_signed]
    signed_pct = sorted_abs * np.sign(sorted_signed)
    
    bars = ax.barh(range(len(sorted_names)), signed_pct, color=bar_colors,
                   alpha=0.85, edgecolor='black', linewidth=0.3, height=0.7)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.set_xlabel('Signed Importance (%)')
    
    best_name = best_models[target_name]
    r2 = results[target_name].iloc[0]['R2_test']
    ax.set_title('{} {} ({}, R²={:.3f})'.format(panel_label, target_name, best_name, r2),
                 fontweight='bold')

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#D62728', edgecolor='black', linewidth=0.3, label='Positive (+)'),
                   Patch(facecolor='#1F77B4', edgecolor='black', linewidth=0.3, label='Negative (-)')]
axes[1, 1].legend(handles=legend_elements, loc='lower right', fontsize=7, framealpha=0.9)

plt.tight_layout(pad=1.0)
out_fig = r'E:\南宁市街区尺度绿色悖论\data\figures\ml_model_final.png'
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()
print('\nFigure saved: {}'.format(out_fig))

# Save results
all_res = []
for t, r in results.items():
    r2 = r.copy()
    r2['Target'] = t
    all_res.append(r2)
pd.concat(all_res).to_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\ml_model_final_results.csv', index=False)
print('Results saved.')
