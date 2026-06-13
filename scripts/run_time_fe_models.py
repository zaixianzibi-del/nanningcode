import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

# Configuration
PANEL_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_full.csv"
MORPH_PATH = r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv"
OUTPUT_DIR = r"e:/南宁市街区尺度绿色悖论/results"
HEAT_RAW_COL = "lst_median"  # use land surface temperature median as raw heat for percentile
O3_RAW_COL = "o3"
DATE_COL = "date"
HOUR_COL = "hour"
GRID_COL = "grid_id"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1) Load data
panel = pd.read_csv(PANEL_PATH, parse_dates=[DATE_COL])
morph = pd.read_csv(MORPH_PATH)

# 2) Merge VPI and BH
use_cols = [GRID_COL, 'vpi', 'bh_mean']
morph_use = morph[use_cols].drop_duplicates(GRID_COL)
df = panel.merge(morph_use, on=GRID_COL, how='left')

# 3) Build CEI from raw percentiles (within same date-hour across grids)
df['heat_pct'] = df.groupby([DATE_COL, HOUR_COL])[HEAT_RAW_COL].transform(
    lambda x: x.rank(pct=True, method='average')
)
df['o3_pct'] = df.groupby([DATE_COL, HOUR_COL])[O3_RAW_COL].transform(
    lambda x: x.rank(pct=True, method='average')
)
df['cei_hour'] = df['heat_pct'] * df['o3_pct']

# 4) Interaction
if 'ndvi' not in df.columns:
    raise KeyError('ndvi column not found in panel file.')
if 'vpi' not in df.columns:
    raise KeyError('vpi column not found after merge. Check MORPH_PATH and join key.')
if 'bh_mean' not in df.columns:
    raise KeyError('bh_mean column not found after merge. Check MORPH_PATH and join key.')

df['ndvi_x_vpi'] = df['ndvi'] * df['vpi']

# 5) Select analysis columns and drop NA
keep_cols = [GRID_COL, DATE_COL, HOUR_COL,
             'heat_anom', 'o3_anom', 'cei_hour',
             'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']

dfm = df[keep_cols].dropna().copy()

# 6) Two-way (date and hour) within transformation to absorb time fixed effects
def twoway_demean(s: pd.Series, g_date: pd.Series, g_hour: pd.Series) -> pd.Series:
    m_date = s.groupby(g_date).transform('mean')
    m_hour = s.groupby(g_hour).transform('mean')
    overall = float(s.mean())
    return s - m_date - m_hour + overall

for col in ['heat_anom', 'o3_anom', 'cei_hour', 'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']:
    dfm[col + '_tw'] = twoway_demean(dfm[col], dfm[DATE_COL], dfm[HOUR_COL])

# 7) Build design matrices (no intercept after demeaning)
X_cols = ['ndvi_tw', 'vpi_tw', 'ndvi_x_vpi_tw', 'bh_mean_tw']

results = {}
for dep, dep_tw in [('heat_anom', 'heat_anom_tw'), ('o3_anom', 'o3_anom_tw'), ('cei_hour', 'cei_hour_tw')]:
    y = dfm[dep_tw]
    X = dfm[X_cols]
    model = sm.OLS(y, X)
    fit = model.fit(cov_type='cluster', cov_kwds={'groups': dfm[GRID_COL]})
    results[dep] = fit

# 8) Summaries to CSV
rows = []
for dep, fit in results.items():
    for var in X_cols:
        rows.append({
            'DV': dep,
            'Var': var.replace('_tw', ''),
            'Coef': fit.params.get(var, np.nan),
            'SE': fit.bse.get(var, np.nan),
            't': fit.tvalues.get(var, np.nan),
            'p': fit.pvalues.get(var, np.nan),
            'N': int(fit.nobs),
            'R2': float(fit.rsquared)
        })

out = pd.DataFrame(rows)
out_path = os.path.join(OUTPUT_DIR, 'time_fe_bh_ndvi_vpi_interaction_results.csv')
out.to_csv(out_path, index=False, encoding='utf-8-sig')

print('Saved results to:', out_path)
print(out.groupby('DV')[['Coef', 'SE', 'p', 'R2']].apply(lambda x: x.to_string(index=False)))
