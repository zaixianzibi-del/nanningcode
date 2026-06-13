# -*- coding: utf-8 -*-
"""
Download Shanghai Outer Ring Expressway (S20) from OpenStreetMap via Overpass API,
then create the "within outer ring" boundary for central Shanghai.
"""
import requests
import json
import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon, Point
from shapely.ops import unary_union, polygonize, linemerge
import os
import pandas as pd

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'

# ============================================================
# Step 1: Download S20 (outer ring expressway) from Overpass API
# ============================================================
print("Downloading Shanghai Outer Ring Expressway (S20) from OSM...")

# Overpass QL query for S20 in Shanghai area
overpass_url = "https://overpass.kumi.systems/api/interpreter"
overpass_query = """
[out:json][timeout:60];
(
  way["ref"="S20"](30.6,121.0,31.6,122.0);
  relation["ref"="S20"](30.6,121.0,31.6,122.0);
);
out body;
>;
out skel qt;
"""

try:
    response = requests.get(overpass_url, params={'data': overpass_query}, timeout=90)
except Exception as e:
    print(f"First mirror failed: {e}, trying lz4.overpass-api.de...")
    overpass_url = "https://lz4.overpass-api.de/api/interpreter"
    response = requests.post(overpass_url, data={'data': overpass_query}, timeout=90)
print(f"Response status: {response.status_code}")

if response.status_code == 200:
    data = response.json()
    elements = data['elements']
    
    # Separate nodes and ways
    nodes = {e['id']: (e['lon'], e['lat']) for e in elements if e['type'] == 'node'}
    ways = [e for e in elements if e['type'] == 'way']
    relations = [e for e in elements if e['type'] == 'relation']
    
    print(f"Found {len(nodes)} nodes, {len(ways)} ways, {len(relations)} relations")
    
    # Build LineStrings from ways
    lines = []
    for way in ways:
        coords = []
        for node_id in way.get('nodes', []):
            if node_id in nodes:
                coords.append(nodes[node_id])
        if len(coords) >= 2:
            lines.append(LineString(coords))
    
    print(f"Built {len(lines)} line segments")
    
    if lines:
        # Merge all lines
        merged = linemerge(lines)
        print(f"Merged geometry type: {merged.geom_type}")
        
        # Save the outer ring road as a shapefile
        ring_gdf = gpd.GeoDataFrame(
            {'name': ['S20_outer_ring'], 'geometry': [merged]},
            crs='EPSG:4326'
        )
        ring_path = os.path.join(boundary_dir, '上海外环线_S20.shp')
        ring_gdf.to_file(ring_path, encoding='utf-8')
        print(f"Saved outer ring line: {ring_path}")
        
        # ============================================================
        # Step 2: Create polygon from the outer ring
        # ============================================================
        # The outer ring is not perfectly closed, so we need to handle that
        # Try polygonize first
        polys = list(polygonize(merged))
        
        if polys:
            outer_ring_poly = unary_union(polys)
            print(f"Polygonized successfully: {len(polys)} polygons")
        else:
            print("Polygonize failed (ring not closed). Using convex hull of line as approximation...")
            # Alternative: buffer the line slightly and use that, or close it manually
            if merged.geom_type == 'MultiLineString':
                all_coords = []
                for line in merged.geoms:
                    all_coords.extend(list(line.coords))
            else:
                all_coords = list(merged.coords)
            
            # Close the ring by connecting endpoints
            # Find the actual ring shape - the S20 is roughly a closed loop
            # Use a small buffer and then get the interior
            buffered = merged.buffer(0.001)  # ~100m buffer
            outer_ring_poly = buffered.convex_hull
            
            # Better approach: try to close the line manually
            if merged.geom_type == 'MultiLineString':
                # Get all coordinates and try to form a polygon
                coords_list = []
                for line in merged.geoms:
                    coords_list.extend(list(line.coords))
                # Remove duplicates while preserving order
                seen = set()
                unique_coords = []
                for c in coords_list:
                    key = (round(c[0], 6), round(c[1], 6))
                    if key not in seen:
                        seen.add(key)
                        unique_coords.append(c)
                # Close the polygon
                if unique_coords[0] != unique_coords[-1]:
                    unique_coords.append(unique_coords[0])
                try:
                    outer_ring_poly = Polygon(unique_coords)
                    if not outer_ring_poly.is_valid:
                        outer_ring_poly = outer_ring_poly.buffer(0)
                    print(f"Created polygon by closing line manually")
                except:
                    print("Manual closure failed, using buffer approach")
                    outer_ring_poly = merged.buffer(0.005)
        
        ring_area_km2 = gpd.GeoDataFrame(
            geometry=[outer_ring_poly], crs='EPSG:4326'
        ).to_crs(epsg=32651).area.iloc[0] / 1e6
        print(f"Outer ring polygon area: {ring_area_km2:.1f} km2")
        
        # Save polygon
        ring_poly_gdf = gpd.GeoDataFrame(
            {'name': ['上海外环以内'], 'geometry': [outer_ring_poly]},
            crs='EPSG:4326'
        )
        ring_poly_path = os.path.join(boundary_dir, '上海外环以内_polygon.shp')
        ring_poly_gdf.to_file(ring_poly_path, encoding='utf-8')
        print(f"Saved outer ring polygon: {ring_poly_path}")
        
        # ============================================================
        # Step 3: Clip districts with outer ring polygon
        # ============================================================
        districts = gpd.read_file(os.path.join(boundary_dir, '上海主城区.shp'))
        
        # Clip all districts with the outer ring
        central_districts = gpd.clip(districts, ring_poly_gdf)
        central_area = central_districts.to_crs(epsg=32651).area.sum() / 1e6
        print(f"\n=== 外环以内各区 ===")
        for _, row in central_districts.iterrows():
            area_i = gpd.GeoDataFrame(geometry=[row.geometry], crs='EPSG:4326').to_crs(epsg=32651).area.iloc[0] / 1e6
            if area_i > 1:
                print(f"  {row['县名']}: {area_i:.1f} km2")
        print(f"Total: {central_area:.1f} km2")
        
        # Save
        out_central = os.path.join(boundary_dir, '上海中心城区_外环以内.shp')
        central_districts.to_file(out_central, encoding='utf-8')
        print(f"Saved: {out_central}")
        
        # Dissolved version
        central_merged = central_districts.dissolve()
        central_merged['name'] = '上海中心城区_外环以内'
        out_cm = os.path.join(boundary_dir, '上海中心城区_外环以内_merged.shp')
        central_merged[['name', 'geometry']].to_file(out_cm, encoding='utf-8')
        print(f"Saved: {out_cm}")
        
    else:
        print("ERROR: No line segments could be built from OSM data")
else:
    print(f"ERROR: Overpass API request failed with status {response.status_code}")
    print(response.text[:500])
