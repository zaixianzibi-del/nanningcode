# -*- coding: utf-8 -*-
"""
Download Shanghai Outer Ring Expressway (S20) from OSM,
reconstruct the ring polygon properly using relation member ordering.
"""
import requests
import json
import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, Point
from shapely.ops import unary_union, polygonize, linemerge, nearest_points
from shapely.validation import make_valid
import os
import pandas as pd

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'

# ============================================================
# Step 1: Download S20 relation with full geometry from Overpass
# ============================================================
print("Downloading S20 relation from OSM...")

overpass_url = "https://overpass.kumi.systems/api/interpreter"
# Get the relation and its member ways with full geometry
overpass_query = """
[out:json][timeout:120];
relation["ref"="S20"]["type"="route"](30.6,121.0,31.6,122.0);
out body;
>;
out skel qt;
"""

response = requests.get(overpass_url, params={'data': overpass_query}, timeout=120)
print(f"Response status: {response.status_code}")

if response.status_code != 200:
    print("Trying alternative endpoint...")
    overpass_url = "https://lz4.overpass-api.de/api/interpreter"
    response = requests.post(overpass_url, data={'data': overpass_query}, timeout=120)
    print(f"Response status: {response.status_code}")

data = response.json()
elements = data['elements']

nodes = {e['id']: (e['lon'], e['lat']) for e in elements if e['type'] == 'node'}
ways_dict = {}
for e in elements:
    if e['type'] == 'way':
        coords = [nodes[nid] for nid in e.get('nodes', []) if nid in nodes]
        if len(coords) >= 2:
            ways_dict[e['id']] = coords

relations = [e for e in elements if e['type'] == 'relation']
print(f"Found {len(nodes)} nodes, {len(ways_dict)} ways, {len(relations)} relations")

# ============================================================
# Step 2: Extract the main route from relation members
# Filter only "outer" or empty role members (main carriageway)
# ============================================================
if relations:
    rel = relations[0]
    members = rel.get('members', [])
    print(f"Relation has {len(members)} members")
    
    # Count roles
    roles = {}
    for m in members:
        r = m.get('role', '')
        roles[r] = roles.get(r, 0) + 1
    print(f"Member roles: {roles}")
    
    # Get way members with empty role or 'outer' (main road, not ramps)
    # In Chinese highway relations, main road often has empty role or 'forward'/'backward'
    main_ways = []
    for m in members:
        if m['type'] == 'way' and m.get('role', '') in ['', 'forward', 'backward', 'outer']:
            wid = m['ref']
            if wid in ways_dict:
                main_ways.append(ways_dict[wid])
    
    print(f"Main carriageway segments: {len(main_ways)}")
    
    # Build lines and merge
    lines = [LineString(coords) for coords in main_ways if len(coords) >= 2]
    
    if lines:
        merged = linemerge(lines)
        print(f"Merged type: {merged.geom_type}")
        
        # Get the longest connected component if MultiLineString
        if merged.geom_type == 'MultiLineString':
            # Sort by length, take the longest continuous segment
            geoms = list(merged.geoms)
            geoms.sort(key=lambda g: g.length, reverse=True)
            print(f"Number of separate lines: {len(geoms)}")
            print(f"Longest line length: {geoms[0].length:.4f} deg")
            
            # Try to connect lines that are close to each other
            # Build the ring by connecting segments end-to-end
            connected = [geoms[0]]
            remaining = geoms[1:]
            
            max_gap = 0.005  # ~500m tolerance
            
            while remaining:
                found = False
                current_end = Point(connected[-1].coords[-1])
                current_start = Point(connected[0].coords[0])
                
                for i, seg in enumerate(remaining):
                    seg_start = Point(seg.coords[0])
                    seg_end = Point(seg.coords[-1])
                    
                    # Try to append to end
                    if current_end.distance(seg_start) < max_gap:
                        connected.append(seg)
                        remaining.pop(i)
                        found = True
                        break
                    elif current_end.distance(seg_end) < max_gap:
                        # Reverse this segment
                        connected.append(LineString(seg.coords[::-1]))
                        remaining.pop(i)
                        found = True
                        break
                    # Try to prepend to start
                    elif current_start.distance(seg_end) < max_gap:
                        connected.insert(0, seg)
                        remaining.pop(i)
                        found = True
                        break
                    elif current_start.distance(seg_start) < max_gap:
                        connected.insert(0, LineString(seg.coords[::-1]))
                        remaining.pop(i)
                        found = True
                        break
                
                if not found:
                    break
            
            print(f"Connected {len(connected)} segments, {len(remaining)} remaining")
            
            # Merge connected segments into one line
            all_coords = []
            for seg in connected:
                if all_coords:
                    all_coords.extend(list(seg.coords)[1:])  # skip first (duplicate)
                else:
                    all_coords.extend(list(seg.coords))
            
            ring_line = LineString(all_coords)
            print(f"Ring line length: {ring_line.length:.4f} deg")
            
        else:
            ring_line = merged
            all_coords = list(ring_line.coords)
        
        # ============================================================
        # Step 3: Close the ring and create polygon
        # ============================================================
        coords_array = np.array(all_coords)
        start = coords_array[0]
        end = coords_array[-1]
        gap = np.sqrt((start[0]-end[0])**2 + (start[1]-end[1])**2)
        print(f"Gap between start and end: {gap:.6f} deg (~{gap*111:.0f} km)")
        
        # Close the polygon
        if gap > 0.0001:
            all_coords.append(tuple(all_coords[0]))
        
        try:
            poly = Polygon(all_coords)
            if not poly.is_valid:
                poly = make_valid(poly)
                # If make_valid returns a collection, get the largest polygon
                if poly.geom_type == 'MultiPolygon':
                    poly = max(poly.geoms, key=lambda p: p.area)
                elif poly.geom_type == 'GeometryCollection':
                    polys_in = [g for g in poly.geoms if g.geom_type in ['Polygon', 'MultiPolygon']]
                    if polys_in:
                        poly = max(polys_in, key=lambda p: p.area)
            
            area_km2 = gpd.GeoDataFrame(
                geometry=[poly], crs='EPSG:4326'
            ).to_crs(epsg=32651).area.iloc[0] / 1e6
            print(f"\nOuter ring polygon area: {area_km2:.1f} km2")
            
            if area_km2 < 400 or area_km2 > 1000:
                print(f"WARNING: Area {area_km2:.1f} km2 seems off (expected ~664 km2)")
                print("The ring may not have been reconstructed correctly.")
                print("Trying alternative: use buffer around merged line...")
                
                # Alternative: use a thin buffer and fill
                all_lines = linemerge(lines)
                buffered = all_lines.buffer(0.0005)  # very thin buffer
                # Get the largest enclosed area
                filled = Polygon(buffered.exterior)
                area_alt = gpd.GeoDataFrame(
                    geometry=[filled], crs='EPSG:4326'
                ).to_crs(epsg=32651).area.iloc[0] / 1e6
                print(f"Buffer-fill area: {area_alt:.1f} km2")
                
                if 400 < area_alt < 1000:
                    poly = filled
                    area_km2 = area_alt
            
            # Save polygon
            ring_poly_gdf = gpd.GeoDataFrame(
                {'name': ['上海外环以内'], 'area_km2': [area_km2]},
                geometry=[poly],
                crs='EPSG:4326'
            )
            ring_poly_path = os.path.join(boundary_dir, '上海外环以内_polygon.shp')
            ring_poly_gdf.to_file(ring_poly_path, encoding='utf-8')
            print(f"Saved: {ring_poly_path}")
            
            # Save line as well
            ring_line_gdf = gpd.GeoDataFrame(
                {'name': ['S20_outer_ring']},
                geometry=[ring_line],
                crs='EPSG:4326'
            )
            ring_line_path = os.path.join(boundary_dir, '上海外环线_S20.shp')
            ring_line_gdf.to_file(ring_line_path, encoding='utf-8')
            print(f"Saved: {ring_line_path}")
            
            # ============================================================
            # Step 4: Clip districts with outer ring polygon
            # ============================================================
            districts = gpd.read_file(os.path.join(boundary_dir, '上海主城区.shp'))
            central = gpd.clip(districts, ring_poly_gdf)
            
            print(f"\n=== 外环以内各区面积 ===")
            total = 0
            rows_to_keep = []
            for idx, row in central.iterrows():
                a = gpd.GeoDataFrame(
                    geometry=[row.geometry], crs='EPSG:4326'
                ).to_crs(epsg=32651).area.iloc[0] / 1e6
                if a > 0.5:
                    print(f"  {row['县名']}: {a:.1f} km2")
                    total += a
                    rows_to_keep.append(idx)
            print(f"  Total: {total:.1f} km2")
            
            central = central.loc[rows_to_keep]
            out_path = os.path.join(boundary_dir, '上海中心城区_外环以内.shp')
            central.to_file(out_path, encoding='utf-8')
            print(f"\nSaved: {out_path}")
            
            # Dissolved
            central_merged = central.dissolve()
            central_merged['name'] = '上海中心城区_外环以内'
            out_path_m = os.path.join(boundary_dir, '上海中心城区_外环以内_merged.shp')
            central_merged[['name', 'geometry']].to_file(out_path_m, encoding='utf-8')
            print(f"Saved: {out_path_m}")
            
        except Exception as e:
            print(f"ERROR creating polygon: {e}")
            import traceback
            traceback.print_exc()
else:
    print("No relation found for S20")
