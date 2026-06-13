# -*- coding: utf-8 -*-
"""
Create Shanghai central urban area shapefiles:
1. 浦西七区 (7 Puxi districts)
2. 外环以内 (within outer ring road) - using OSM data for outer ring
"""
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString
from shapely.ops import unary_union, polygonize, split
import os

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'
output_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'

# Load district-level Shanghai data
districts = gpd.read_file(os.path.join(boundary_dir, '上海主城区.shp'))
print("All districts:")
print(districts[['县名']].to_string())

# ============================================================
# Method 1: 浦西七区 (traditional central city without Pudong)
# ============================================================
core_7_names = ['黄浦区', '徐汇区', '长宁区', '静安区', '普陀区', '虹口区', '杨浦区']
core_7 = districts[districts['县名'].isin(core_7_names)].copy()
print(f"\n=== 浦西七区 ===")
print(f"Selected: {list(core_7['县名'])}")
core_7_area = core_7.to_crs(epsg=32651).area.sum() / 1e6
print(f"Total area: {core_7_area:.1f} km2")

# Save individual districts
out_path_7 = os.path.join(output_dir, '上海浦西七区.shp')
core_7.to_file(out_path_7, encoding='utf-8')
print(f"Saved: {out_path_7}")

# Save merged (dissolved) boundary
core_7_merged = core_7.dissolve()
core_7_merged['name'] = '上海浦西七区'
out_path_7m = os.path.join(output_dir, '上海浦西七区_merged.shp')
core_7_merged[['name', 'geometry']].to_file(out_path_7m, encoding='utf-8')
print(f"Saved: {out_path_7m}")

# ============================================================
# Method 2: 中心城区 = 浦西七区 + 浦东(外环以内)
# Try to get outer ring road from OSM
# ============================================================
print("\n=== Attempting to get outer ring road from OSM ===")
try:
    import osmnx as ox
    
    # Search for Shanghai outer ring expressway (外环高速 / S20)
    # The outer ring road is known as S20 in Shanghai
    # Query by name
    tags = {'ref': 'S20'}
    # Get road network within Shanghai bounds
    shanghai_full = gpd.read_file(os.path.join(boundary_dir, '上海.shp'))
    bounds = shanghai_full.total_bounds  # [minx, miny, maxx, maxy]
    
    print("Downloading S20 (outer ring) from OSM...")
    # Use graph_from_polygon or features_from_polygon
    outer_ring_gdf = ox.features_from_polygon(
        shanghai_full.geometry.iloc[0],
        tags={'highway': True, 'ref': 'S20'}
    )
    
    if len(outer_ring_gdf) > 0:
        print(f"Found {len(outer_ring_gdf)} OSM features for S20")
        # Extract linestring geometries
        lines = outer_ring_gdf[outer_ring_gdf.geometry.type.isin(['LineString', 'MultiLineString'])]
        if len(lines) > 0:
            merged_line = unary_union(lines.geometry)
            print(f"Merged line type: {merged_line.geom_type}")
            
            # Try to create polygon from the ring road
            # The outer ring is roughly circular, so we can try polygonize
            if merged_line.geom_type in ['MultiLineString', 'LineString']:
                polys = list(polygonize(merged_line))
                if polys:
                    outer_ring_poly = unary_union(polys)
                    print(f"Created polygon from outer ring, area: {outer_ring_poly.area:.4f} deg2")
                    
                    # Clip Pudong with outer ring
                    pudong = districts[districts['县名'] == '浦东新区'].copy()
                    pudong_clipped = gpd.clip(pudong, gpd.GeoDataFrame(geometry=[outer_ring_poly], crs='EPSG:4326'))
                    
                    # Combine: 浦西七区 + 浦东外环以内
                    central_city = gpd.GeoDataFrame(
                        pd.concat([core_7[['县名', 'geometry']], pudong_clipped[['县名', 'geometry']]], ignore_index=True),
                        crs='EPSG:4326'
                    )
                    central_area = central_city.to_crs(epsg=32651).area.sum() / 1e6
                    print(f"\n=== 中心城区(外环以内) ===")
                    print(f"Districts: {list(central_city['县名'])}")
                    print(f"Total area: {central_area:.1f} km2")
                    
                    out_path_central = os.path.join(output_dir, '上海中心城区_外环以内.shp')
                    central_city.to_file(out_path_central, encoding='utf-8')
                    print(f"Saved: {out_path_central}")
                    
                    # Also save dissolved version
                    central_merged = central_city.dissolve()
                    central_merged['name'] = '上海中心城区_外环以内'
                    out_path_cm = os.path.join(output_dir, '上海中心城区_外环以内_merged.shp')
                    central_merged[['name', 'geometry']].to_file(out_path_cm, encoding='utf-8')
                    print(f"Saved: {out_path_cm}")
                else:
                    print("Could not create polygon from outer ring lines (not closed)")
                    print("Falling back to buffer method...")
    else:
        print("No S20 features found in OSM, trying alternative query...")
        raise Exception("No S20 found")
        
except ImportError:
    print("osmnx not installed. Using district-level approximation.")
    print("To get precise outer ring boundary, install osmnx: pip install osmnx")
except Exception as e:
    print(f"OSM method failed: {e}")
    print("\nFallback: Creating 中心城区 = 浦西七区 + 全浦东 (approximate)")

# ============================================================
# Fallback: 浦西七区 + 浦东全区 (as upper bound)
# ============================================================
import pandas as pd
core_8_names = ['黄浦区', '徐汇区', '长宁区', '静安区', '普陀区', '虹口区', '杨浦区', '浦东新区']
core_8 = districts[districts['县名'].isin(core_8_names)].copy()
core_8_area = core_8.to_crs(epsg=32651).area.sum() / 1e6
print(f"\n=== 浦西七区 + 浦东全区 (上界近似) ===")
print(f"Selected: {list(core_8['县名'])}")
print(f"Total area: {core_8_area:.1f} km2")

out_path_8 = os.path.join(output_dir, '上海中心城区_七区加浦东.shp')
core_8.to_file(out_path_8, encoding='utf-8')
print(f"Saved: {out_path_8}")

# Dissolved version
core_8_merged = core_8.dissolve()
core_8_merged['name'] = '上海中心城区_七区加浦东'
out_path_8m = os.path.join(output_dir, '上海中心城区_七区加浦东_merged.shp')
core_8_merged[['name', 'geometry']].to_file(out_path_8m, encoding='utf-8')
print(f"Saved: {out_path_8m}")

print("\n=== Summary ===")
print(f"浦西七区: ~{core_7_area:.0f} km2 (文献最常用核心区)")
print(f"七区+浦东全区: ~{core_8_area:.0f} km2 (含浦东郊区部分)")
print(f"如需精确外环以内边界(~664 km2)，需要外环线(S20)矢量数据裁剪浦东")
