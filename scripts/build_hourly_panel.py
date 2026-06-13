# -*- coding: utf-8 -*-
"""
Build Shanghai hourly panel: Heat_Anomaly (t2m 1km), O3_Anomaly, CEI
All at grid x date x hour resolution (246K rows)
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===== Load =====
print('='*70)
print('Step 1: Load t2m and O3 hourly panels')
print('='*70)
t2m = pd.read_csv(f'{BASE}/data/panel/shanghai_t2m_hourly_1km.csv')
o3 = pd.read_csv(f'{BASE}/data/panel/shanghai_o3_hourly_panel.csv')
static = pd.read_csv(f'{BASE}/data/panel/shanghai_grid_cross_section_clean.csv')

# Merge
panel = o3[['grid_id','date','hour','O3','time_id']].merge(
    t2m[['grid_id','date','hour','t2m_1km']], on=['grid_id','date','hour'], how='inner')
panel = panel.merge(static[['grid_id','NDVI_Mean','VPI','Building_Density','lon','lat']],
                    on='grid_id', how='left')
panel = panel.dropna(subset=['t2m_1km','O3','NDVI_Mean','VPI'])

n_grids = panel['grid_id'].nunique()
n_dates = panel['date'].nunique()
n_hours = panel['hour'].nunique()
print(f'  Panel: {len(panel):,} rows, {n_grids} grids, {n_dates} dates, {n_hours} hours')

# ===== Heat Anomaly =====
print('\n' + '='*70)
print('Step 2: Heat_Anomaly = t2m_1km - city_mean_t')
print('='*70)
city_t2m = panel.groupby('time_id')['t2m_1km'].transform('mean')
panel['Heat_Anomaly'] = panel['t2m_1km'] - city_t2m
ha = panel['Heat_Anomaly']
print(f'  mean={ha.mean():.4f}, std={ha.std():.3f}, range=[{ha.min():.2f}, {ha.max():.2f}]')
print(f'  Spatial std per slot: {panel.groupby("time_id")["Heat_Anomaly"].std().mean():.3f} C')

# ===== O3 Anomaly =====
print('\n' + '='*70)
print('Step 3: O3_Anomaly = O3 - city_mean_t')
print('='*70)
city_o3 = panel.groupby('time_id')['O3'].transform('mean')
panel['O3_Anomaly'] = panel['O3'] - city_o3
oa = panel['O3_Anomaly']
print(f'  mean={oa.mean():.4f}, std={oa.std():.3f}, range=[{oa.min():.2f}, {oa.max():.2f}]')

# ===== CEI =====
print('\n' + '='*70)
print('Step 4: CEI = heat_pctl x o3_pctl (per time slot)')
print('='*70)
panel['heat_pctl'] = panel.groupby('time_id')['t2m_1km'].rank(pct=True)
panel['o3_pctl'] = panel.groupby('time_id')['O3'].rank(pct=True)
panel['CEI'] = panel['heat_pctl'] * panel['o3_pctl']
print(f'  heat_pctl: mean={panel["heat_pctl"].mean():.3f}, std={panel["heat_pctl"].std():.3f}')
print(f'  o3_pctl:   mean={panel["o3_pctl"].mean():.3f}, std={panel["o3_pctl"].std():.3f}')
print(f'  CEI:       mean={panel["CEI"].mean():.3f}, std={panel["CEI"].std():.3f}')

# ===== Save =====
out = f'{BASE}/data/panel/shanghai_hourly_panel_full.csv'
panel.to_csv(out, index=False)
print(f'\n  Saved: {out}')
print(f'  Columns: {list(panel.columns)}')

# ===== Summary =====
print('\n' + '='*70)
print('Summary: Shanghai Hourly Panel')
print('='*70)
print(f'  N = {len(panel):,} (grids={n_grids}, dates={n_dates}, hours/day={n_hours})')
for v in ['Heat_Anomaly','O3_Anomaly','CEI']:
    s = panel[v]
    print(f'  {v:15s}: mean={s.mean():>8.4f}  std={s.std():>7.3f}  [{s.min():.3f}, {s.max():.3f}]')
print('\nDone.')
