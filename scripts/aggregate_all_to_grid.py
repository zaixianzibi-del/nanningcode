# -*- coding: utf-8 -*-
"""
Aggregate all raw data sources to the 1km grid.
Produces a single cross-sectional CSV: one row per grid cell.
"""
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.warp import transform_bounds
from shapely.geometry import box, Point
import os, sys, zipfile, warnings, shutil, tempfile
warnings.filterwarnings('ignore')

# ===========================================================
# 0. Paths & Grid
# ===========================================================
BASE = r'E:\南宁市街区尺度绿色悖论\data'

grid_wgs = gpd.read_file(os.path.join(BASE, 'grid', 'shanghai_grid_1km.shp'))
grid_utm = gpd.read_file(os.path.join(BASE, 'grid', 'shanghai_grid_1km_utm.shp'))
N = len(grid_wgs)
print(f'Grid cells: {N}')

# Result dataframe
df = grid_wgs[['grid_id', 'lon', 'lat', 'frac_insid']].copy()
df.rename(columns={'frac_insid': 'frac_inside'}, inplace=True)


# ===========================================================
# Helper: zonal stats from raster
# ===========================================================
def zonal_stats_raster(raster_path, grid_gdf, stats=['mean'], band=1, nodata=None):
    """Compute zonal statistics for each grid cell from a raster."""
    results = {s: np.full(len(grid_gdf), np.nan) for s in stats}
    
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        grid_reproj = grid_gdf.to_crs(raster_crs)
        
        for i, row in grid_reproj.iterrows():
            try:
                out_image, out_transform = rio_mask(src, [row.geometry], 
                                                     crop=True, all_touched=True,
                                                     nodata=nodata)
                data = out_image[band - 1]
                if nodata is not None:
                    data = data[data != nodata]
                else:
                    data = data[~np.isnan(data)]
                data = data[np.isfinite(data)]
                
                if len(data) == 0:
                    continue
                    
                for s in stats:
                    if s == 'mean':
                        results[s][i] = np.mean(data)
                    elif s == 'std':
                        results[s][i] = np.std(data)
                    elif s == 'median':
                        results[s][i] = np.median(data)
                    elif s == 'max':
                        results[s][i] = np.max(data)
                    elif s == 'min':
                        results[s][i] = np.min(data)
                    elif s == 'count':
                        results[s][i] = len(data)
                    elif s.startswith('frac_gt_'):
                        threshold = float(s.split('_')[-1])
                        results[s][i] = np.mean(data > threshold)
                    elif s.startswith('frac_eq_'):
                        val = int(s.split('_')[-1])
                        results[s][i] = np.mean(data == val)
            except Exception:
                continue
    
    return results


# ===========================================================
# 2. NDVI (Sentinel-2, 10m)
# ===========================================================
print('\n--- Step 2: NDVI ---')
ndvi_path = os.path.join(BASE, 'NDVI_greenness', 'Shanghai_S2_NDVI_summer_median_2019_10m.tif')

if os.path.exists(ndvi_path):
    ndvi_stats = zonal_stats_raster(ndvi_path, grid_wgs, 
                                     stats=['mean', 'std', 'frac_gt_0.6'])
    df['NDVI_Mean'] = ndvi_stats['mean']
    df['NDVI_Std'] = ndvi_stats['std']
    df['High_NDVI_Frac'] = ndvi_stats['frac_gt_0.6']
    print(f'  NDVI_Mean: {df["NDVI_Mean"].describe().to_dict()}')
else:
    print(f'  WARNING: {ndvi_path} not found')


# ===========================================================
# 3. LST (Landsat 30m)
# ===========================================================
print('\n--- Step 3: LST ---')
lst_path = os.path.join(BASE, 'LST_Landsat', 'Shanghai_Landsat8_LST_summer_mean_2019_30m.tif')

if os.path.exists(lst_path):
    lst_stats = zonal_stats_raster(lst_path, grid_wgs, stats=['mean'])
    df['LST_Mean'] = lst_stats['mean']
    city_mean_lst = np.nanmean(df['LST_Mean'])
    df['Heat_Anomaly'] = df['LST_Mean'] - city_mean_lst
    print(f'  City mean LST: {city_mean_lst:.2f} C')
    print(f'  Heat_Anomaly range: [{df["Heat_Anomaly"].min():.2f}, {df["Heat_Anomaly"].max():.2f}]')
else:
    print(f'  WARNING: {lst_path} not found')


# ===========================================================
# 4. O3 (ChinaHighO3, 1km hourly -> summer afternoon mean)
# ===========================================================
print('\n--- Step 4: O3 ---')
import netCDF4

o3_dir = os.path.join(BASE, 'O3_ChinaHighO3')
# Collect all .nc files
nc_files = []
for root, dirs, files in os.walk(o3_dir):
    for f in files:
        if f.endswith('.nc'):
            nc_files.append(os.path.join(root, f))

# Filter to afternoon hours (13:00-16:00 Shanghai = 05:00-08:00 UTC)
afternoon_utc = ['0500', '0600', '0700', '0800']
nc_afternoon = [f for f in nc_files if any(f.endswith(h + '.nc') for h in afternoon_utc)]
print(f'  Found {len(nc_files)} total, {len(nc_afternoon)} afternoon files')

if len(nc_afternoon) > 0:
    # Get grid centroids for extraction
    lons = df['lon'].values
    lats = df['lat'].values
    
    # Pre-compute lat/lon indices (same grid for all files)
    tmp_nc = os.path.join(tempfile.gettempdir(), '_tmp_o3.nc')
    shutil.copy2(nc_afternoon[0], tmp_nc)
    ds0 = netCDF4.Dataset(tmp_nc)
    lat_nc = ds0.variables['lat'][:]
    lon_nc = ds0.variables['lon'][:]
    ds0.close()
    os.remove(tmp_nc)
    
    lat_indices = np.array([np.argmin(np.abs(lat_nc - lats[j])) for j in range(N)])
    lon_indices = np.array([np.argmin(np.abs(lon_nc - lons[j])) for j in range(N)])
    
    # Accumulate O3 values per grid cell
    o3_accum = np.zeros(N)
    o3_count = np.zeros(N)
    n_ok = 0
    
    for nc_path in nc_afternoon:
        try:
            shutil.copy2(nc_path, tmp_nc)
            ds = netCDF4.Dataset(tmp_nc)
            o3_data = ds.variables['O3'][:]
            ds.close()
            os.remove(tmp_nc)
            
            o3_2d = np.array(o3_data, dtype=np.float32)
            
            for j in range(N):
                val = o3_2d[lat_indices[j], lon_indices[j]]
                if np.isfinite(val) and 0 < val < 500:
                    o3_accum[j] += val
                    o3_count[j] += 1
            n_ok += 1
        except Exception as e:
            if n_ok == 0:
                print(f'  Error on first file: {e}')
            continue
    
    print(f'  Successfully read {n_ok} files')
    
    o3_mean = np.where(o3_count > 0, o3_accum / o3_count, np.nan)
    df['O3_Mean'] = o3_mean
    city_mean_o3 = np.nanmean(o3_mean)
    df['O3_Anomaly'] = df['O3_Mean'] - city_mean_o3
    print(f'  O3 files processed: {int(o3_count.max())} per cell')
    print(f'  City mean O3: {city_mean_o3:.2f}')
    print(f'  O3_Anomaly range: [{df["O3_Anomaly"].min():.2f}, {df["O3_Anomaly"].max():.2f}]')
    
    # CEI: compound exposure index
    if 'Heat_Anomaly' in df.columns:
        heat_pct = df['LST_Mean'].rank(pct=True)
        o3_pct = df['O3_Mean'].rank(pct=True)
        df['CEI'] = heat_pct * o3_pct
        print(f'  CEI range: [{df["CEI"].min():.3f}, {df["CEI"].max():.3f}]')
else:
    print('  WARNING: No O3 files found')


# ===========================================================
# 5. OSM Road Network + POI
# ===========================================================
print('\n--- Step 5: OSM Road & POI ---')
osm_zip = os.path.join(BASE, 'road_network_OSM', 'shanghai-260522-free.gpkg.zip')

if os.path.exists(osm_zip):
    import fiona
    
    # Extract gpkg to temp (avoid vsizip path issues)
    tmp_gpkg = os.path.join(tempfile.gettempdir(), 'shanghai.gpkg')
    if not os.path.exists(tmp_gpkg):
        with zipfile.ZipFile(osm_zip) as zf:
            for name in zf.namelist():
                if name.endswith('.gpkg'):
                    print(f'  Extracting {name} to temp...')
                    with zf.open(name) as src, open(tmp_gpkg, 'wb') as dst:
                        dst.write(src.read())
                    break
    
    layers = fiona.listlayers(tmp_gpkg)
    print(f'  GPKG layers: {layers}')
    
    # --- Roads ---
    print(f'  Loading roads...')
    roads = gpd.read_file(tmp_gpkg, layer='gis_osm_roads_free')
    roads_utm = roads.to_crs('EPSG:32651')
    print(f'  Total roads: {len(roads)}')
    
    # Classify roads
    major_types = ['motorway', 'motorway_link', 'trunk', 'trunk_link', 
                  'primary', 'primary_link']
    minor_types = ['secondary', 'secondary_link', 'tertiary', 'tertiary_link']
    
    major_roads = roads_utm[roads_utm['fclass'].isin(major_types)]
    minor_roads = roads_utm[roads_utm['fclass'].isin(minor_types)]
    print(f'  Major roads: {len(major_roads)}, Minor roads: {len(minor_roads)}')
    
    # Build spatial index for faster queries
    from shapely.strtree import STRtree
    major_tree = STRtree(major_roads.geometry.values)
    minor_tree = STRtree(minor_roads.geometry.values)
    
    major_density = np.zeros(N)
    minor_density = np.zeros(N)
    dist_arterial = np.full(N, np.nan)
    
    for i, cell in grid_utm.iterrows():
        cell_geom = cell.geometry
        
        # Major road density (km per cell)
        mj_idx = major_tree.query(cell_geom, predicate='intersects')
        if len(mj_idx) > 0:
            clipped = major_roads.geometry.iloc[mj_idx].intersection(cell_geom)
            major_density[i] = clipped.length.sum() / 1000
        
        # Minor road density
        mn_idx = minor_tree.query(cell_geom, predicate='intersects')
        if len(mn_idx) > 0:
            clipped = minor_roads.geometry.iloc[mn_idx].intersection(cell_geom)
            minor_density[i] = clipped.length.sum() / 1000
        
        # Distance to nearest major road (from cell centroid)
        centroid = cell_geom.centroid
        nearest_idx = major_tree.nearest(centroid)
        dist_arterial[i] = centroid.distance(major_roads.geometry.iloc[nearest_idx])
        
        if (i + 1) % 100 == 0:
            print(f'    Road processed {i+1}/{N}')
    
    df['Major_Road_Density'] = major_density
    df['Minor_Road_Density'] = minor_density
    df['Dist_to_Arterial'] = dist_arterial
    print(f'  Major_Road_Density: mean={np.mean(major_density):.3f} km/cell')
    print(f'  Dist_to_Arterial: mean={np.nanmean(dist_arterial):.0f} m')
    
    # --- POI (from transport + traffic + pois layers) ---
    print(f'  Loading POI layers...')
    all_pois = []
    for lyr in ['gis_osm_transport_free', 'gis_osm_traffic_free', 'gis_osm_pois_free']:
        if lyr in layers:
            p = gpd.read_file(tmp_gpkg, layer=lyr)
            all_pois.append(p)
            print(f'    {lyr}: {len(p)} features, fclass: {p["fclass"].nunique()} types')
    
    pois_all = gpd.GeoDataFrame(pd.concat(all_pois, ignore_index=True))
    pois_all = pois_all.set_crs('EPSG:4326', allow_override=True)
    pois_utm = pois_all.to_crs('EPSG:32651') if len(pois_all) > 0 else gpd.GeoDataFrame()
    print(f'  Total POIs combined: {len(pois_utm)}, CRS: {pois_utm.crs}')
    
    if len(pois_utm) > 0:
        traffic_types = ['bus_stop', 'bus_station', 'railway_station', 'railway_halt',
                        'subway_entrance', 'fuel', 'parking', 'parking_bicycle',
                        'taxi', 'car_rental', 'station', 'stop',
                        'tram_stop', 'halt']
        industrial_types = ['industrial', 'warehouse', 'factory', 'works']
        
        traffic_pois = pois_utm[pois_utm['fclass'].isin(traffic_types)]
        industrial_pois = pois_utm[pois_utm['fclass'].isin(industrial_types)]
        print(f'  Traffic POIs: {len(traffic_pois)}, Industrial POIs: {len(industrial_pois)}')
        
        traffic_density = np.zeros(N)
        industrial_density = np.zeros(N)
        
        if len(traffic_pois) > 0:
            traffic_tree = STRtree(traffic_pois.geometry.values)
            for i, cell in grid_utm.iterrows():
                idx = traffic_tree.query(cell.geometry, predicate='intersects')
                traffic_density[i] = len(idx)
        
        if len(industrial_pois) > 0:
            ind_tree = STRtree(industrial_pois.geometry.values)
            for i, cell in grid_utm.iterrows():
                idx = ind_tree.query(cell.geometry, predicate='intersects')
                industrial_density[i] = len(idx)
        
        df['Traffic_POI_Density'] = traffic_density
        df['Industrial_POI_Density'] = industrial_density
        print(f'  Traffic POI total: {int(traffic_density.sum())}')
        print(f'  Industrial POI total: {int(industrial_density.sum())}')
    
    # Clean temp
    if os.path.exists(tmp_gpkg):
        os.remove(tmp_gpkg)
else:
    print(f'  WARNING: {osm_zip} not found')


# ===========================================================
# 6. Building Height (CNBH 10m)
# ===========================================================
print('\n--- Step 6: Building Height ---')
bh_files = [
    os.path.join(BASE, 'building_height', 'CNBH10m_X121Y29.tif'),
    os.path.join(BASE, 'building_height', 'CNBH10m_X121Y31.tif'),
]
bh_existing = [f for f in bh_files if os.path.exists(f)]

if len(bh_existing) > 0:
    # Merge multiple tiles using VRT or sequential processing
    bh_mean = np.full(N, np.nan)
    bh_std = np.full(N, np.nan)
    bh_max = np.full(N, np.nan)
    bh_density = np.full(N, np.nan)  # fraction of pixels with height > 0
    
    for i, row in grid_wgs.iterrows():
        all_data = []
        for bh_path in bh_existing:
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
            valid = combined[combined > 0]  # buildings only
            bh_density[i] = len(valid) / len(combined) if len(combined) > 0 else 0
            if len(valid) > 0:
                bh_mean[i] = np.mean(valid)
                bh_std[i] = np.std(valid)
                bh_max[i] = np.max(valid)
    
    df['Building_Height_Mean'] = bh_mean
    df['Building_Height_Std'] = bh_std
    df['Building_Height_Max'] = bh_max
    df['Building_Density'] = bh_density
    print(f'  Building_Height_Mean: {np.nanmean(bh_mean):.1f} m')
    print(f'  Building_Density: {np.nanmean(bh_density):.3f}')
else:
    print(f'  WARNING: No CNBH files found')


# ===========================================================
# 7. Land Cover (CLCD 30m)
# ===========================================================
print('\n--- Step 7: CLCD Land Cover ---')
clcd_path = os.path.join(BASE, 'CLCD', 'CLCD_v01_2019_albert_shanghai.tif')

if os.path.exists(clcd_path):
    # CLCD classes: 1=Cropland, 2=Forest, 3=Shrub, 4=Grassland,
    # 5=Water, 6=Snow, 7=Barren, 8=Impervious, 9=Wetland
    clcd_stats = zonal_stats_raster(clcd_path, grid_wgs, 
                                     stats=['frac_eq_2', 'frac_eq_3', 'frac_eq_4',
                                            'frac_eq_8', 'frac_eq_5', 'frac_eq_1'])
    df['Forest_Frac'] = clcd_stats['frac_eq_2']
    df['Shrub_Frac'] = clcd_stats['frac_eq_3']
    df['Grass_Frac'] = clcd_stats['frac_eq_4']
    df['Impervious_Frac'] = clcd_stats['frac_eq_8']
    df['Water_Frac'] = clcd_stats['frac_eq_5']
    df['Cropland_Frac'] = clcd_stats['frac_eq_1']
    df['Green_Frac'] = df['Forest_Frac'] + df['Shrub_Frac'] + df['Grass_Frac']
    print(f'  Impervious: {df["Impervious_Frac"].mean():.3f}')
    print(f'  Green: {df["Green_Frac"].mean():.3f}')
else:
    print(f'  WARNING: {clcd_path} not found')


# ===========================================================
# 8. ERA5 Meteorology
# ===========================================================
print('\n--- Step 8: ERA5 Meteorology ---')
era5_zip = os.path.join(BASE, 'ERA5_meteorology', r'准确时间', '3609933f3f7f3c3c23ed6bf1d02cc411.zip')

if os.path.exists(era5_zip):
    import tempfile
    
    # Extract to temp for netCDF4 access (avoids Chinese path issue)
    tmp_dir = tempfile.mkdtemp()
    
    with zipfile.ZipFile(era5_zip) as zf:
        for name in zf.namelist():
            zf.extract(name, tmp_dir)
    
    instant_path = os.path.join(tmp_dir, 'data_stream-oper_stepType-instant.nc')
    accum_path = os.path.join(tmp_dir, 'data_stream-oper_stepType-accum.nc')
    
    # Process instant variables
    ds = netCDF4.Dataset(instant_path)
    lon_era = ds.variables['longitude'][:]
    lat_era = ds.variables['latitude'][:]
    
    # Convert lon from 0-360 to -180-180
    lon_era = np.where(lon_era > 180, lon_era - 360, lon_era)
    sort_idx = np.argsort(lon_era)
    lon_era = lon_era[sort_idx]
    
    # Shanghai approximate center
    sh_lon, sh_lat = 121.45, 31.2
    lon_idx = np.argmin(np.abs(lon_era - sh_lon))
    lat_idx = np.argmin(np.abs(lat_era - sh_lat))
    
    # Take 3x3 window around Shanghai and average
    t2m = ds.variables['t2m'][:, lat_idx-1:lat_idx+2, :][:, :, sort_idx][:, :, lon_idx-1:lon_idx+2]
    d2m = ds.variables['d2m'][:, lat_idx-1:lat_idx+2, :][:, :, sort_idx][:, :, lon_idx-1:lon_idx+2]
    u10 = ds.variables['u10'][:, lat_idx-1:lat_idx+2, :][:, :, sort_idx][:, :, lon_idx-1:lon_idx+2]
    v10 = ds.variables['v10'][:, lat_idx-1:lat_idx+2, :][:, :, sort_idx][:, :, lon_idx-1:lon_idx+2]
    blh = ds.variables['blh'][:, lat_idx-1:lat_idx+2, :][:, :, sort_idx][:, :, lon_idx-1:lon_idx+2]
    ds.close()
    
    # Summer means (all time steps, all spatial cells -> single value)
    t2m_mean = np.nanmean(t2m) - 273.15  # K -> C
    d2m_mean = np.nanmean(d2m) - 273.15
    
    # RH from Magnus formula
    a, b = 17.625, 243.04
    rh_mean = 100 * np.exp((a * d2m_mean) / (b + d2m_mean)) / np.exp((a * t2m_mean) / (b + t2m_mean))
    
    ws_mean = np.nanmean(np.sqrt(u10**2 + v10**2))
    wd_mean = np.degrees(np.arctan2(np.nanmean(u10), np.nanmean(v10))) + 180
    blh_mean = np.nanmean(blh)
    
    # Solar radiation
    ds2 = netCDF4.Dataset(accum_path)
    lon_era2 = ds2.variables['longitude'][:]
    lat_era2 = ds2.variables['latitude'][:]
    lon_era2 = np.where(lon_era2 > 180, lon_era2 - 360, lon_era2)
    sort_idx2 = np.argsort(lon_era2)
    lon_era2 = lon_era2[sort_idx2]
    lon_idx2 = np.argmin(np.abs(lon_era2 - sh_lon))
    lat_idx2 = np.argmin(np.abs(lat_era2 - sh_lat))
    
    ssr = ds2.variables['ssr'][:, lat_idx2-1:lat_idx2+2, :][:, :, sort_idx2][:, :, lon_idx2-1:lon_idx2+2]
    ds2.close()
    ssr_mean = np.nanmean(ssr) / 3600  # J/m2 -> W/m2
    
    # ERA5 is constant across the study area (25km resolution)
    df['T2m'] = t2m_mean
    df['RH'] = rh_mean
    df['Wind_Speed'] = ws_mean
    df['Wind_Dir'] = wd_mean
    df['BLH'] = blh_mean
    df['Solar_Rad'] = ssr_mean
    
    print(f'  T2m: {t2m_mean:.1f} C')
    print(f'  RH: {rh_mean:.1f} %')
    print(f'  Wind Speed: {ws_mean:.1f} m/s')
    print(f'  BLH: {blh_mean:.0f} m')
    print(f'  Solar Rad: {ssr_mean:.0f} W/m2')
    
    # Clean up temp
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
else:
    print(f'  WARNING: ERA5 zip not found')


# ===========================================================
# 9. Save final dataset
# ===========================================================
print('\n--- Step 9: Save ---')
out_csv = os.path.join(BASE, 'panel', 'shanghai_grid_cross_section.csv')
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
df.to_csv(out_csv, index=False)
print(f'Saved: {out_csv}')
print(f'Shape: {df.shape}')
print(f'\nColumns:\n{list(df.columns)}')
print(f'\nDescriptive stats:\n{df.describe().T.to_string()}')
