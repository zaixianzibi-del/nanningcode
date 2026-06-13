import pandas as pd
import statsmodels.api as sm

panel = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_downscaled.csv", parse_dates=['date'])
morph = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv", usecols=['grid_id', 'vpi', 'bh_mean'])

df = panel.merge(morph, on='grid_id', how='left')
df['ndvi_x_vpi'] = df['ndvi'] * df['vpi']

for col in ['heat_anom', 'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']:
    date_mean = df.groupby('date')[col].transform('mean')
    hour_mean = df.groupby('hour')[col].transform('mean')
    overall = df[col].mean()
    df[col + '_tw'] = df[col] - date_mean - hour_mean + overall

df = df.dropna(subset=['heat_anom_tw', 'ndvi_tw', 'vpi_tw', 'ndvi_x_vpi_tw', 'bh_mean_tw'])

X = df[['ndvi_tw', 'vpi_tw', 'ndvi_x_vpi_tw', 'bh_mean_tw']]
model = sm.OLS(df['heat_anom_tw'], X)
fit = model.fit(cov_type='cluster', cov_kwds={'groups': df['grid_id']})

print(fit.params)
print(fit.summary())
