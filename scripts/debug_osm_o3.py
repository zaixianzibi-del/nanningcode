# -*- coding: utf-8 -*-
import geopandas as gpd
import os

# --- Check OSM ---
gpkg_path = '/vsizip/E:/南宁市街区尺度绿色悖论/data/road_network_OSM/shanghai-260522-free.gpkg.zip/shanghai.gpkg'

print('=== OSM Roads ===')
roads = gpd.read_file(gpkg_path, layer='gis_osm_roads_free')
print(f'Total roads: {len(roads)}')
print(f'CRS: {roads.crs}')
vc = roads['fclass'].value_counts()
print(f'fclass value counts:\n{vc.to_string()}')

major = ['motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link']
minor = ['secondary', 'secondary_link', 'tertiary', 'tertiary_link']
mj = roads[roads['fclass'].isin(major)]
mn = roads[roads['fclass'].isin(minor)]
print(f'\nMajor roads: {len(mj)}')
print(f'Minor roads: {len(mn)}')
print(f'Major bounds: {mj.total_bounds}')

print('\n=== OSM POI ===')
pois = gpd.read_file(gpkg_path, layer='gis_osm_pois_free')
print(f'Total POIs: {len(pois)}')
poi_vc = pois['fclass'].value_counts()
print(f'Top 20 POI fclass:\n{poi_vc.head(20).to_string()}')

# Check traffic-related
traffic_types = ['bus_stop', 'bus_station', 'railway_station',
                 'subway_entrance', 'fuel', 'parking', 'taxi', 'car_rental']
tp = pois[pois['fclass'].isin(traffic_types)]
print(f'\nTraffic POIs: {len(tp)}')

# --- Check O3 ---
print('\n=== O3 NetCDF ===')
import shutil, netCDF4, numpy as np
o3_dir = r'E:\南宁市街区尺度绿色悖论\data\O3_ChinaHighO3'
nc_files = []
for root, dirs, files in os.walk(o3_dir):
    for f in files:
        if f.endswith('.nc'):
            nc_files.append(os.path.join(root, f))
print(f'NC files found: {len(nc_files)}')
print(f'Sample: {nc_files[0]}')

# Test copy + read
dst = r'E:\tmp_o3_test.nc'
shutil.copy2(nc_files[0], dst)
ds = netCDF4.Dataset(dst)
o3 = ds.variables['O3'][:]
lat = ds.variables['lat'][:]
lon = ds.variables['lon'][:]
print(f'O3 shape: {o3.shape}, dtype: {o3.dtype}')
print(f'O3 range: [{o3.min()}, {o3.max()}]')

# Shanghai grid lookup
sh_lat, sh_lon = 31.2, 121.45
lat_idx = np.argmin(np.abs(lat - sh_lat))
lon_idx = np.argmin(np.abs(lon - sh_lon))
val = o3[lat_idx, lon_idx]
print(f'Shanghai pixel: O3={val} (lat_idx={lat_idx}, lon_idx={lon_idx})')
print(f'lat[{lat_idx}]={lat[lat_idx]:.4f}, lon[{lon_idx}]={lon[lon_idx]:.4f}')

# Check scale factor
scale = getattr(ds.variables['O3'], 'scale_factor', None)
offset = getattr(ds.variables['O3'], 'add_offset', None)
fill = getattr(ds.variables['O3'], '_FillValue', None)
print(f'scale_factor={scale}, add_offset={offset}, _FillValue={fill}')
ds.close()
os.remove(dst)
