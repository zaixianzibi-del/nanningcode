// ============================================================
// GEE Script 02: MODIS Aqua Daily LST for Shanghai (2019 JJA)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Exports: summer mean LST (cross-sectional model dependent variable)
// ============================================================

// 1. Load study area
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// 2. Load MODIS Aqua LST (MYD11A1, overpass ~13:30 local)
var modisLST = ee.ImageCollection('MODIS/061/MYD11A1')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom)
  .select(['LST_Day_1km', 'QC_Day']);

// 3. QC mask + Kelvin to Celsius
var processLST = function(image) {
  var qc = image.select('QC_Day');
  // Bits 0-1: 00=good, 01=other quality
  var qaMask = qc.bitwiseAnd(3).lte(1);
  var lst = image.select('LST_Day_1km')
    .multiply(0.02)
    .subtract(273.15)
    .rename('LST_Day_C');
  return lst.updateMask(qaMask)
    .copyProperties(image, ['system:time_start']);
};

var lstC = modisLST.map(processLST);
print('MODIS LST scenes:', lstC.size());

// 4. Summer mean LST
var summerMean = lstC.mean().clip(roiGeom);

Export.image.toDrive({
  image: summerMean,
  description: 'Shanghai_MODIS_LST_summer_mean_2019',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Note: Using cross-sectional design (summer mean per grid cell).
// Heat_Anomaly = grid_mean_LST - city_mean_LST, computed in Python.

// ============================================================
// B. Landsat 8 LST at 30m (thermal band native 100m, resampled to 30m)
//    Summer median composite for high-resolution heat pattern
// ============================================================

// Cloud mask for Landsat 8 SR (Collection 2)
function maskL8sr(image) {
  var qa = image.select('QA_PIXEL');
  var cloud = qa.bitwiseAnd(1 << 3).eq(0);      // cloud
  var shadow = qa.bitwiseAnd(1 << 4).eq(0);     // cloud shadow
  return image.updateMask(cloud).updateMask(shadow);
}

// Landsat 8 LST calculation from thermal band (Band 10)
var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom)
  .filter(ee.Filter.lt('CLOUD_COVER', 40))
  .map(maskL8sr);

print('Landsat 8 scenes:', l8.size());

// ST_B10 is surface temperature (scale 0.00341802, offset 149.0) -> Kelvin
var addLST = function(image) {
  var lst = image.select('ST_B10')
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename('LST_C');
  return lst.copyProperties(image, ['system:time_start']);
};

var l8LST = l8.map(addLST);

// Summer mean LST at 30m
var landsatLST = l8LST.mean().clip(roiGeom);

Export.image.toDrive({
  image: landsatLST,
  description: 'Shanghai_Landsat8_LST_summer_mean_2019_30m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring S20');
Map.addLayer(summerMean, {min: 30, max: 50, palette: ['blue', 'yellow', 'red']}, 'MODIS Summer Mean LST 1km');
Map.addLayer(landsatLST, {min: 25, max: 50, palette: ['blue', 'yellow', 'red']}, 'Landsat LST 30m');
