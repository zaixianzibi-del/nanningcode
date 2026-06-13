# -*- coding: utf-8 -*-
"""
Extract CLCD land cover fractions per 1km grid for Nanning.
CLCD classes: 1=Cropland, 2=Forest, 3=Shrub, 4=Grassland, 5=Water,
              6=Snow/Ice, 7=Barren, 8=Impervious, 9=Wetland
Output variables per grid:
  - frac_cropland, frac_forest, frac_shrub, frac_grassland,
    frac_water, frac_barren, frac_impervious, frac_wetland
  - frac_green = forest + shrub + grassland
  - landscape_diversity (Shannon index)
  - n_lc_types (number of land cover types)
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load data
# ===========================================================
print('Loading CLCD raster...')
clcd_path = f'{BASE}/data/CLCD/CLCD_v01_2019_albert_guangxi.tif'
src = rasterio.open(clcd_path)

# Load grid and boundary
grid = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
bnd = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

# Reproject grid to CLCD CRS (Albers)
grid_alb = grid.to_crs(src.crs)
print(f'  Grid cells: {len(grid_alb)}')
print(f'  CLCD CRS: Albers Equal Area')

# ===========================================================
# 2. Crop CLCD to Nanning extent (memory efficient)
# ===========================================================
print('Cropping CLCD to Nanning boundary...')
bnd_alb = bnd.to_crs(src.crs).dissolve()
out_image, out_transform = rio_mask(src, bnd_alb.geometry, crop=True, nodata=0)
clcd = out_image[0]
print(f'  Cropped shape: {clcd.shape}')
src.close()

# ===========================================================
# 3. Extract per-grid land cover fractions
# ===========================================================
print('Extracting land cover fractions per grid...')

LC_CLASSES = {1: 'cropland', 2: 'forest', 3: 'shrub', 4: 'grassland',
              5: 'water', 7: 'barren', 8: 'impervious', 9: 'wetland'}

# Pixel coords
ox, oy = out_transform[2], out_transform[5]
px, py = out_transform[0], out_transform[4]  # px>0, py<0
nrows, ncols = clcd.shape

results = []
for idx, row in grid_alb.iterrows():
    gid = row['grid_id']
    minx, miny, maxx, maxy = row.geometry.bounds

    c0 = max(0, int((minx - ox) / px))
    c1 = min(ncols, int(np.ceil((maxx - ox) / px)))
    r0 = max(0, int((maxy - oy) / py))
    r1 = min(nrows, int(np.ceil((miny - oy) / py)))

    if r0 >= r1 or c0 >= c1:
        results.append({'grid_id': gid})
        continue

    block = clcd[r0:r1, c0:c1]
    valid = block[block > 0]
    n_valid = len(valid)

    rec = {'grid_id': gid}
    if n_valid == 0:
        results.append(rec)
        continue

    # Fractions
    for cls_id, cls_name in LC_CLASSES.items():
        rec[f'frac_{cls_name}'] = np.sum(valid == cls_id) / n_valid

    # Derived: green fraction
    rec['frac_green'] = rec.get('frac_forest', 0) + rec.get('frac_shrub', 0) + rec.get('frac_grassland', 0)

    # Landscape diversity (Shannon index)
    fracs = np.array([rec.get(f'frac_{cn}', 0) for cn in LC_CLASSES.values()])
    fracs = fracs[fracs > 0]
    rec['shannon_diversity'] = -np.sum(fracs * np.log(fracs)) if len(fracs) > 1 else 0.0

    # Number of land cover types
    rec['n_lc_types'] = int(np.sum(fracs > 0))

    results.append(rec)

    if (idx + 1) % 2000 == 0:
        print(f'  Processed {idx+1}/{len(grid_alb)} grids...')

lc_df = pd.DataFrame(results)

# Fill NaN fractions with 0
frac_cols = [c for c in lc_df.columns if c.startswith('frac_') or c in ['shannon_diversity', 'n_lc_types']]
lc_df[frac_cols] = lc_df[frac_cols].fillna(0)

print(f'\n  Grid cells with data: {(lc_df["frac_impervious"] > 0).sum()}')

# ===========================================================
# 4. Summary stats
# ===========================================================
print('\n' + '='*70)
print('CLCD LAND COVER FRACTIONS (per 1km grid)')
print('='*70)
for col in frac_cols:
    s = lc_df[col]
    print(f'  {col:25s}  mean={s.mean():.4f}  std={s.std():.4f}  range=[{s.min():.4f}, {s.max():.4f}]')

# ===========================================================
# 5. Save
# ===========================================================
out_path = f'{BASE}/data/panel/nanning_grid_clcd_landcover.csv'
lc_df.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(f'Columns: {list(lc_df.columns)}')
print('Done.')
