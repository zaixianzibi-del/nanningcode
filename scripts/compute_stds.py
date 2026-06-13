import pandas as pd

panel = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_gridhour_panel_downscaled.csv", parse_dates=['date'])
morph = pd.read_csv(r"e:/南宁市街区尺度绿色悖论/data/panel/nanning_grid_morphology_vpi.csv", usecols=['grid_id', 'vpi', 'bh_mean'])

panel = panel.merge(morph, on='grid_id', how='left')
panel['ndvi_x_vpi'] = panel['ndvi'] * panel['vpi']

analysis_cols = ['heat_anom', 'o3_anom', 'CEI', 'ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']
stds_raw = panel[analysis_cols].std(ddof=0)

# two-way demeaning
def two_way_demean(df, col):
    date_mean = df.groupby('date')[col].transform('mean')
    hour_mean = df.groupby('hour')[col].transform('mean')
    overall = df[col].mean()
    return df[col] - date_mean - hour_mean + overall

for col in analysis_cols:
    panel[col + '_tw'] = two_way_demean(panel, col)

stds_tw = panel[[col + '_tw' for col in analysis_cols]].std(ddof=0)

print('Raw stds:')
print(stds_raw)
print('\nTwo-way demeaned stds:')
print(stds_tw)
