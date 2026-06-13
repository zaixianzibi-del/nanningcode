import pandas as pd
import statsmodels.api as sm
import numpy as np

panel = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_downscaled.csv")
morph = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv", usecols=["grid_id", "vpi", "bh_mean"])

agg = panel.groupby('grid_id')[['heat_anom', 'o3_anom', 'CEI', 'ndvi']].mean().reset_index()
agg = agg.merge(morph, on='grid_id', how='left')
agg['ndvi_x_vpi'] = agg['ndvi'] * agg['vpi']

def standardize(series: pd.Series) -> pd.Series:
    mu = series.mean()
    sigma = series.std(ddof=0)
    if np.isclose(sigma, 0):
        return pd.Series(np.zeros_like(series), index=series.index)
    return (series - mu) / sigma

for col in ['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']:
    agg[col + '_z'] = standardize(agg[col])

agg = agg.dropna(subset=['heat_anom_z', 'o3_anom_z', 'CEI_z', 'ndvi_z', 'vpi_z', 'ndvi_x_vpi_z', 'bh_mean_z'])

def run(dep_col):
    X = agg[['ndvi_z', 'vpi_z', 'ndvi_x_vpi_z', 'bh_mean_z']]
    X = sm.add_constant(X)
    y = agg[dep_col]
    fit = sm.OLS(y, X).fit()
    return fit

fit_heat = run('heat_anom_z')
fit_o3 = run('o3_anom_z')
fit_cei = run('CEI_z')

for name, fit in [('Heat', fit_heat), ('O3', fit_o3), ('CEI', fit_cei)]:
    print('\n', name, 'coefficients:')
    print(fit.params)
    print('R2:', fit.rsquared)
