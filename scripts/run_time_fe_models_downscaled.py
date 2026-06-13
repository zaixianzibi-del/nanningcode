import os
import pandas as pd
import statsmodels.api as sm

PANEL_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_downscaled.csv"
MORPH_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv"
OUTPUT_PATH = r"e:/南宁市街区尺度绿色悖论/results/time_fe_downscaled_results.csv"

panel = pd.read_csv(PANEL_PATH, parse_dates=['date'])
morph = pd.read_csv(MORPH_PATH, usecols=['grid_id', 'vpi', 'bh_mean'])

df = panel.merge(morph, on='grid_id', how='left')

df['ndvi_x_vpi'] = df['ndvi'] * df['vpi']

# Two-way demeaning to impose date and hour fixed effects
def two_way_demean(series, dates, hours):
    date_mean = series.groupby(dates).transform('mean')
    hour_mean = series.groupby(hours).transform('mean')
    overall = series.mean()
    return series - date_mean - hour_mean + overall

analysis_cols = ['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']
for col in analysis_cols:
    df[col + '_tw'] = two_way_demean(df[col], df['date'], df['hour'])

# Drop rows with missing values
fe_cols = [col + '_tw' for col in analysis_cols]
df_model = df.dropna(subset=fe_cols + ['grid_id']).copy()

X_cols = ['ndvi_tw', 'vpi_tw', 'ndvi_x_vpi_tw', 'bh_mean_tw']

def run_model(dep_col):
    y = df_model[dep_col]
    X = df_model[X_cols]
    model = sm.OLS(y, X)
    return model.fit(cov_type='cluster', cov_kwds={'groups': df_model['grid_id']})

results = {
    'Heat_Anomaly': run_model('heat_anom_tw'),
    'O3_Anomaly': run_model('o3_anom_tw'),
    'CEI': run_model('CEI_tw'),
}

rows = []
for dv, fit in results.items():
    for var in X_cols:
        rows.append({
            'DV': dv,
            'Var': var.replace('_tw', ''),
            'Coef': fit.params[var],
            'SE': fit.bse[var],
            't': fit.tvalues[var],
            'p': fit.pvalues[var],
            'N': int(fit.nobs),
            'R2': float(fit.rsquared)
        })

out = pd.DataFrame(rows)
out.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
print('Saved results to:', OUTPUT_PATH)
print(out)
