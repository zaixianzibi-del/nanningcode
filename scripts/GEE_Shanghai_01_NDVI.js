// ============================================================
// GEE Script 01: Sentinel-2 NDVI for Shanghai Outer Ring (2019 JJA)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Exports: 10m NDVI only (aggregate to 1km locally in Python)
// ============================================================

// 1. Load study area
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// 2. Cloud masking for Sentinel-2 SR
function maskS2clouds(image) {
  var scl = image.select('SCL');
  var mask = scl.gte(4).and(scl.lte(6));
  return image.updateMask(mask);
}

// 3. Load Sentinel-2 SR, 2019 summer (JJA)
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(maskS2clouds);

print('S2 scenes:', s2.size());

// 4. Compute NDVI
var addNDVI = function(image) {
  return image.addBands(
    image.normalizedDifference(['B8', 'B4']).rename('NDVI')
  );
};
var s2NDVI = s2.map(addNDVI);

// 5. Summer median NDVI at 10m
var ndvi10m = s2NDVI.select('NDVI').median().clip(roiGeom);

// 6. Export 10m NDVI (full resolution, for local aggregation)
Export.image.toDrive({
  image: ndvi10m,
  description: 'Shanghai_S2_NDVI_summer_median_2019_10m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Note: Mean_NDVI, High_NDVI_Fraction, NDVI_Std, Green_Aggregation
// will all be computed locally in Python from the 10m NDVI GeoTIFF,
// allowing flexible grid alignment and custom aggregation methods.

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring S20');
Map.addLayer(ndvi10m, {min: 0, max: 0.8, palette: ['white', 'green', 'darkgreen']}, 'NDVI 10m');