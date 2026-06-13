# -*- coding: utf-8 -*-
"""
Clean the cross-sectional dataset:
1. Remove LST outliers (bad Landsat pixels)
2. Recalculate Heat_Anomaly
3. Fix Building_Density (height threshold >= 3m)
4. Filter edge cells (frac_inside < 0.5)
5. Drop constant/empty variables
6. Recalculate CEI
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
import os

BASE = r'E:\南宁市街区尺度绿色悖论\data'
df = pd.read_csv(os.path.join(BASE, 'panel', 'shanghai_grid_cross_section.csv'))
print(f'Original: {df.shape}')

# --- 1. Fix LST outliers ---
# Landsat LST < 25°C in Shanghai summer is clearly bad pixel contamination
bad_lst = df['LST_Mean'] < 25
print(f'\nLST outliers (<25°C): {bad_lst.sum()} cells')
df.loc[bad_lst, 'LST_Mean'] = np.nan
df.loc[bad_lst, 'Heat_Anomaly'] = np.nan

# Recalculate Heat_Anomaly with clean data
city_mean_lst = df['LST_Mean'].mean()
df['Heat_Anomaly'] = df['LST_Mean'] - city_mean_lst
print(f'City mean LST (cleaned): {city_mean_lst:.2f}°C')
print(f'Heat_Anomaly range: [{df["Heat_Anomaly"].min():.2f}, {df["Heat_Anomaly"].max():.2f}]')

# --- 2. Fix Building_Density ---
# CNBH assigns height to roads/parking etc. Use >= 3m as "building" threshold
print('\n--- Recalculating Building_Density (height >= 3m) ---')
grid_wgs = gpd.read_file(os.path.join(BASE, 'grid', 'shanghai_grid_1km.shp'))
bh_files = [
    os.path.join(BASE, 'building_height', 'CNBH10m_X121Y29.tif'),
    os.path.join(BASE, 'building_height', 'CNBH10m_X121Y31.tif'),
]
N = len(df)
bh_density_3m = np.full(N, np.nan)

for i, row in grid_wgs.iterrows():
    all_data = []
    for bh_path in bh_files:
        if not os.path.exists(bh_path):
            continue
        try:
            with rasterio.open(bh_path) as src:
                geom_reproj = gpd.GeoSeries([row.geometry], crs='EPSG:4326').to_crs(src.crs)
                out_image, _ = rio_mask(src, geom_reproj.geometry,
                                        crop=True, all_touched=True)
                data = out_image[0]
                data = data[np.isfinite(data)]
                if len(data) > 0:
                    all_data.append(data)
        except Exception:
            continue
    if len(all_data) > 0:
        combined = np.concatenate(all_data)
        bh_density_3m[i] = np.mean(combined >= 3)

df['Building_Density'] = bh_density_3m
print(f'Building_Density (>=3m): mean={np.nanmean(bh_density_3m):.3f}')

# --- 3. Filter edge cells ---
edge_mask = df['frac_inside'] < 0.5
print(f'\nEdge cells (frac_inside<0.5): {edge_mask.sum()}')
df_clean = df[~edge_mask].copy().reset_index(drop=True)
print(f'After filtering: {df_clean.shape[0]} cells')

# --- 4. Recalculate anomalies on filtered data ---
city_mean_lst2 = df_clean['LST_Mean'].mean()
df_clean['Heat_Anomaly'] = df_clean['LST_Mean'] - city_mean_lst2

city_mean_o3 = df_clean['O3_Mean'].mean()
df_clean['O3_Anomaly'] = df_clean['O3_Mean'] - city_mean_o3

# CEI: percentile product
heat_pct = df_clean['LST_Mean'].rank(pct=True)
o3_pct = df_clean['O3_Mean'].rank(pct=True)
df_clean['CEI'] = heat_pct * o3_pct

# --- 5. Drop constant/empty variables ---
drop_cols = ['Industrial_POI_Density',  # all zero
             'Shrub_Frac',              # all zero in urban Shanghai
             'T2m', 'RH', 'Wind_Speed', 'Wind_Dir', 'BLH', 'Solar_Rad']  # ERA5 constant
df_clean = df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns])
print(f'\nDropped constant/empty columns: {drop_cols}')

# --- 6. Summary ---
print(f'\n=== Final Dataset ===')
print(f'Shape: {df_clean.shape}')
print(f'Columns: {list(df_clean.columns)}')
print(f'\nDescriptive stats:')
print(df_clean.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

print(f'\n=== Key Correlations ===')
key_vars = ['NDVI_Mean', 'High_NDVI_Frac', 'Heat_Anomaly', 'O3_Anomaly', 'CEI',
            'Building_Height_Mean', 'Building_Density', 'Major_Road_Density',
            'Minor_Road_Density', 'Dist_to_Arterial', 'Impervious_Frac']
corr_df = df_clean[key_vars].corr()
print('\nNDVI correlations:')
for col in key_vars[2:]:
    r = corr_df.loc['NDVI_Mean', col]
    print(f'  NDVI_Mean vs {col}: r={r:.3f}')

# --- 7. Save ---
out_path = os.path.join(BASE, 'panel', 'shanghai_grid_cross_section_clean.csv')
df_clean.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
