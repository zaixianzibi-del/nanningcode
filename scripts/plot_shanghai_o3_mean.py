"""
Plot mean O3 spatial distribution for Shanghai, 2019 summer (Jun-Aug), 13:00-16:00.
Uses raw ChinaHighO3 NetCDF data and Shanghai boundary shapefile.
"""
import os, glob, re
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import xarray as xr
import rasterio
from rasterio.mask import mask
from rasterio.transform import from_origin

BASE = Path(r"E:\green_paradox\data")

# --- Load Shanghai boundary ---
shp_path = BASE / "boundary" / "上海.shp"
shanghai = gpd.read_file(shp_path)
print("Shanghai CRS:", shanghai.crs)
print("Shanghai bounds:", shanghai.total_bounds)

# Reproject to WGS84 if needed
if shanghai.crs is not None and shanghai.crs.to_epsg() != 4326:
    shanghai = shanghai.to_crs(epsg=4326)

shanghai_geom = shanghai.geometry.unary_union

# --- Collect O3 files ---
o3_dir = BASE / "O3_ChinaHighO3"
# Find all .nc files
all_nc = []
for subdir in o3_dir.iterdir():
    if subdir.is_dir():
        inner = subdir / subdir.name
        if inner.is_dir():
            all_nc.extend(list(inner.glob("*.nc")))

print(f"Total nc files found: {len(all_nc)}")

# Filter: 2019 Jun-Aug, hour 13-16
pattern = re.compile(r"CHAP_O3_H1K_(\d{8})_(\d{4})\.nc$")
selected_files = []
for f in all_nc:
    m = pattern.search(f.name)
    if not m:
        continue
    date_str, hour_str = m.group(1), m.group(2)
    dt = datetime.strptime(date_str + hour_str, "%Y%m%d%H%M")
    if dt.year == 2019 and dt.month in (6, 7, 8) and dt.hour in (13, 14, 15, 16):
        selected_files.append((dt, f))

selected_files.sort()
print(f"Selected files for Shanghai: {len(selected_files)} (Jun-Aug 2019, 13:00-16:00)")

if len(selected_files) == 0:
    raise ValueError("No O3 files found for the specified period!")

# --- Process files: read, reproject if needed, clip to Shanghai ---
# First file to determine grid structure
dt0, f0 = selected_files[0]
ds0 = xr.open_dataset(str(f0))
print("Dataset vars:", list(ds0.data_vars))
print("Dataset dims:", ds0.dims)

# Find O3 variable
var_name = None
for v in ds0.data_vars:
    if "o3" in v.lower() or "ozone" in v.lower():
        var_name = v
        break
if var_name is None:
    var_name = list(ds0.data_vars)[0]
print("Using variable:", var_name)

# Check coordinates
lat_name = "lat" if "lat" in ds0.coords else "latitude" if "latitude" in ds0.coords else None
lon_name = "lon" if "lon" in ds0.coords else "longitude" if "longitude" in ds0.coords else None
if lat_name is None:
    for c in ds0.coords:
        if "lat" in c.lower():
            lat_name = c
            break
if lon_name is None:
    for c in ds0.coords:
        if "lon" in c.lower():
            lon_name = c
            break
print(f"Coords: lon={lon_name}, lat={lat_name}")

# Get Shanghai bounds in WGS84
minx, miny, maxx, maxy = shanghai.total_bounds
# Add buffer
buf = 0.5
minx_b, miny_b = minx - buf, miny - buf
maxx_b, maxy_b = maxx + buf, maxy + buf

# --- Accumulate O3 arrays ---
arrays = []
valid_count = 0

for i, (dt, fpath) in enumerate(selected_files):
    try:
        ds = xr.open_dataset(str(fpath))
        da = ds[var_name]
        
        # Select by lat/lon bounds
        if lat_name and lon_name:
            da_sub = da.sel(**{lat_name: slice(maxy_b, miny_b), lon_name: slice(minx_b, maxx_b)})
        else:
            da_sub = da
        
        vals = da_sub.values
        if vals.ndim == 3:
            vals = vals[0]  # remove time dim if present
        elif vals.ndim == 2:
            pass
        else:
            continue
        
        # Replace fill values
        fill_val = ds[var_name].attrs.get("_FillValue", -999)
        vals = np.where((vals == fill_val) | (vals < 0), np.nan, vals)
        
        # Only keep arrays with valid data
        if np.isnan(vals).all():
            continue
            
        arrays.append(vals)
        valid_count += 1
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(selected_files)} files, valid={valid_count}")
        ds.close()
    except Exception as e:
        print(f"  Skip {fpath.name}: {e}")
        continue

print(f"Valid arrays accumulated: {valid_count}")

if valid_count == 0:
    raise ValueError("No valid O3 data found!")

# Stack and compute mean
# Need to align arrays - they might have different shapes
# Use the first array as reference shape
ref_shape = arrays[0].shape
aligned = []
for arr in arrays:
    if arr.shape == ref_shape:
        aligned.append(arr)
    else:
        # Skip mismatched shapes for simplicity
        pass

print(f"Aligned arrays: {len(aligned)}")
stack = np.dstack(aligned)  # shape (lat, lon, n)
o3_mean = np.nanmean(stack, axis=2)

# --- Create a raster-like plot using imshow ---
# Get lat/lon from first file
ds_ref = xr.open_dataset(str(selected_files[0][1]))
if lat_name and lon_name:
    lats = ds_ref[lat_name].values
    lons = ds_ref[lon_name].values
    if lats.ndim == 1 and lons.ndim == 1:
        # Subset to Shanghai bounds
        lat_mask = (lats >= miny_b) & (lats <= maxy_b)
        lon_mask = (lons >= minx_b) & (lons <= maxx_b)
        lats = lats[lat_mask]
        lons = lons[lon_mask]
    elif lats.ndim == 2:
        # 2D coords - just use bounds for plotting
        lats = lats
        lons = lons
else:
    lats = np.arange(o3_mean.shape[0])
    lons = np.arange(o3_mean.shape[1])

ds_ref.close()

# --- Compute transform for raster operations ---
from rasterio import Affine
if lats.ndim == 1 and lons.ndim == 1:
    res = abs(lons[1] - lons[0]) if len(lons) > 1 else 0.01
    transform = Affine.translation(lons.min() - res/2, lats.max() + res/2) * Affine.scale(res, -res)
else:
    transform = Affine.identity()

# --- Mask pixels outside Shanghai boundary ---
from rasterio.features import rasterize
shanghai_mask = rasterize(
    [(g, 1) for g in shanghai.geometry],
    out_shape=o3_mean.shape,
    transform=transform,
    fill=0,
    all_touched=True,
    dtype=np.uint8
).astype(bool)

o3_masked = np.where(shanghai_mask, o3_mean, np.nan)

# --- Plot ---
fig, ax = plt.subplots(figsize=(12, 10))

# Use masked array for transparency
o3_ma = np.ma.masked_where(np.isnan(o3_masked) | (~shanghai_mask), o3_masked)
vmin = np.nanpercentile(o3_masked[np.isfinite(o3_masked)], 1)
vmax = np.nanpercentile(o3_masked[np.isfinite(o3_masked)], 99)

im = ax.imshow(o3_ma, origin="upper", extent=[lons.min(), lons.max(), lats.min(), lats.max()],
               cmap="YlOrRd", vmin=vmin, vmax=vmax)

# Overlay Shanghai boundary
shanghai.boundary.plot(ax=ax, color="black", linewidth=1.5)

ax.set_title(f"Shanghai O3 Mean Concentration\n2019 Summer (Jun-Aug) 13:00-16:00 (n={valid_count} hours)\n"
             f"Valid pixels inside boundary: {np.isfinite(o3_masked).sum()}/{shanghai_mask.sum()}",
             fontsize=12)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

# Colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.6)
cbar.set_label("O3 Concentration (ug/m3)")

plt.tight_layout()
outfig = BASE / "figures" / "shanghai_o3_mean_2019summer_13-16_v2.png"
outfig.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(outfig, dpi=300, bbox_inches="tight")
print(f"Saved: {outfig}")
plt.close()

# --- Save as GeoTIFF for GIS use ---
if lats.ndim == 1 and lons.ndim == 1:
    res = lons[1] - lons[0] if len(lons) > 1 else 0.01
    transform = from_origin(lons.min(), lats.max(), res, res)
    
    outtif = BASE / "figures" / "shanghai_o3_mean_2019summer_13-16.tif"
    with rasterio.open(
        str(outtif),
        "w",
        driver="GTiff",
        height=o3_mean.shape[0],
        width=o3_mean.shape[1],
        count=1,
        dtype=o3_mean.dtype,
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(o3_mean, 1)
    print(f"Saved GeoTIFF: {outtif}")

print("Done!")
