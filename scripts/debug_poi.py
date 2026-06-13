# -*- coding: utf-8 -*-
import geopandas as gpd
import tempfile, zipfile, os

osm_zip = r'E:\南宁市街区尺度绿色悖论\data\road_network_OSM\shanghai-260522-free.gpkg.zip'
tmp = os.path.join(tempfile.gettempdir(), 'shanghai.gpkg')
if not os.path.exists(tmp):
    with zipfile.ZipFile(osm_zip) as zf:
        with zf.open('shanghai.gpkg') as s, open(tmp, 'wb') as d:
            d.write(s.read())

for lyr in ['gis_osm_transport_free', 'gis_osm_traffic_free']:
    p = gpd.read_file(tmp, layer=lyr)
    print(f'\n=== {lyr} ({len(p)} rows) ===')
    print(f'Columns: {list(p.columns)}')
    vc = p['fclass'].value_counts()
    print(f'fclass values:\n{vc.to_string()}')
    print(f'Geom types: {p.geom_type.value_counts().to_string()}')
