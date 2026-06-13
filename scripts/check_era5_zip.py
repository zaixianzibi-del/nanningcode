# -*- coding: utf-8 -*-
import zipfile
import os
import netCDF4
import numpy as np

zpath = r'E:\南宁市街区尺度绿色悖论\data\ERA5_meteorology\准确时间\3609933f3f7f3c3c23ed6bf1d02cc411.zip'
out_dir = r'E:\南宁市街区尺度绿色悖论\data\ERA5_meteorology\准确时间'

# Extract the smaller accum file first
zf = zipfile.ZipFile(zpath)
target = 'data_stream-oper_stepType-accum.nc'
print(f'Extracting {target}...')
zf.extract(target, out_dir)
print('Done.')

# Inspect
fpath = os.path.join(out_dir, target)
ds = netCDF4.Dataset(fpath)
print(f'\n=== {target} ===')
print(f'Variables: {list(ds.variables.keys())}')
for v in ds.variables:
    if v not in ['longitude', 'latitude', 'time', 'expver', 'number']:
        var = ds.variables[v]
        units = getattr(var, 'units', '?')
        long_name = getattr(var, 'long_name', '?')
        print(f'  {v}: shape={var.shape}, units={units}, name={long_name}')
lon = ds.variables['longitude'][:]
lat = ds.variables['latitude'][:]
print(f'Lon: {lon.min():.2f} - {lon.max():.2f} (n={len(lon)})')
print(f'Lat: {lat.min():.2f} - {lat.max():.2f} (n={len(lat)})')
t = ds.variables['time']
print(f'Time: {len(t)} steps, units={t.units}')
# Show first and last time
import cftime
times = netCDF4.num2date(t[:], t.units, t.calendar if hasattr(t, 'calendar') else 'standard')
print(f'Time range: {times[0]} to {times[-1]}')
ds.close()
