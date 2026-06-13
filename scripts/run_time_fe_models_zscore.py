import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

PANEL_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_downscaled.csv"
MORPH_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv"
OUTPUT_PATH = r"e:/南宁市街区尺度绿色悖论/results/time_fe_bh_ndvi_vpi_interaction_results_zscore.csv"

# Load data
panel = pd.read_csv(PANEL_PATH, parse_dates=['date'])
morph = pd.read_csv(MORPH_PATH, usecols=['grid_id', 'vpi', 'bh_mean'])

df = panel.merge(morph, on='grid_id', how='left')

# Z-score standardization (population std, ddof=0)
def zscore(series: pd.Series) -> pd.Series:
    mu = series.mean()
    sigma = series.std(ddof=0)
    if np.isclose(sigma, 0):
        return pd.Series(np.zeros_like(series), index=series.index)
    return (series - mu) / sigma

for col in ['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'bh_mean']:
    df[col + '_z'] = zscore(df[col])

# Interaction term in z-space
df['ndvi_x_vpi_z'] = df['ndvi_z'] * df['vpi_z']

# Two-way demeaning to absorb date & hour fixed effects
def two_way_demean(series: pd.Series, dates: pd.Series, hours: pd.Series) -> pd.Series:
    date_mean = series.groupby(dates).transform('mean')
    hour_mean = series.groupby(hours).transform('mean')
    overall = series.mean()
    return series - date_mean - hour_mean + overall

for col in ['heat_anom_z', 'o3_anom_z', 'CEI_z', 'ndvi_z', 'vpi_z', 'ndvi_x_vpi_z', 'bh_mean_z']:
    df[col + '_tw'] = two_way_demean(df[col], df['date'], df['hour'])

# Drop rows with missing values in any analysis column
fe_cols = ['heat_anom_z_tw', 'o3_anom_z_tw', 'CEI_z_tw', 'ndvi_z_tw', 'vpi_z_tw', 'ndvi_x_vpi_z_tw', 'bh_mean_z_tw']
df_model = df.dropna(subset=fe_cols).copy()

X_cols = ['ndvi_z_tw', 'vpi_z_tw', 'ndvi_x_vpi_z_tw', 'bh_mean_z_tw']

def run_model(dep_col: str) -> sm.regression.linear_model.RegressionResultsWrapper:
    y = df_model[dep_col]
    X = df_model[X_cols]
    model = sm.OLS(y, X)
    return model.fit(cov_type='cluster', cov_kwds={'groups': df_model['grid_id']})

results = {
    'Heat_Anomaly': run_model('heat_anom_z_tw'),
    'O3_Anomaly': run_model('o3_anom_z_tw'),
    'CEI': run_model('CEI_z_tw')
}

rows = []
for dv, fit in results.items():
    for var in X_cols:
        rows.append({
            'DV': dv,
            'Var': var.replace('_z_tw', ''),
            'Coef': fit.params[var],
            'SE': fit.bse[var],
            't': fit.tvalues[var],
            'p': fit.pvalues[var],
            'N': int(fit.nobs),
            'R2': float(fit.rsquared)
        })

out_df = pd.DataFrame(rows)
out_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
print(f'Saved standardized FE results to: {OUTPUT_PATH}')
print(out_df)
