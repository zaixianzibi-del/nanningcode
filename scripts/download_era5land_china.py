# -*- coding: utf-8 -*-
"""
Download ERA5-Land hourly data for China
Variables: 2m temperature, 2m dewpoint temperature, 10m u/v wind
Period: 2019-06-01 to 2019-08-31, 13:00-16:00 UTC+8 (05:00-08:00 UTC)
Resolution: 0.1 degree (~9km)

Prerequisites:
  pip install cdsapi
  Create ~/.cdsapirc with your CDS API key:
    url: https://cds.climate.copernicus.eu/api
    key: <your-uid>:<your-api-key>
"""
import cdsapi

c = cdsapi.Client()

# Shanghai bounding box (with buffer): N31.5, W121.0, S31.0, E121.8
# UTC+8 afternoon 13:00-16:00 = UTC 05:00-08:00
months = ['06', '07', '08']
days = [str(d).zfill(2) for d in range(1, 32)]
times = ['05:00', '06:00', '07:00', '08:00']  # UTC, = 13-16 Beijing time

output_file = r'E:\南宁市街区尺度绿色悖论\data\ERA5_meteorology\ERA5Land_Shanghai_2019JJA_1300-1600.nc'

print('Downloading Shanghai ERA5-Land (all JJA at once)...')

c.retrieve(
    'reanalysis-era5-land',
    {
        'variable': [
            '2m_temperature',
            '2m_dewpoint_temperature',
            '10m_u_component_of_wind',
            '10m_v_component_of_wind',
        ],
        'year': '2019',
        'month': months,
        'day': days,
        'time': times,
        'area': [31.5, 121.0, 31.0, 121.8],  # N, W, S, E (Shanghai only)
        'data_format': 'netcdf',
    },
    output_file
)
print(f'  Saved: {output_file}')

print('\nAll downloads complete!')
