// ============================================
// GEE Script: Export Sentinel-2 NDVI for Nanning (2019 Summer)
// Using Sentinel-2 for better coverage (5-day revisit, 10m)
// ============================================

// 1. Define study area (Nanning main urban area bounding box)
var nanningGeom = ee.Geometry.Rectangle([107.76, 22.21, 108.86, 23.55]);

// 2. Cloud masking function for Sentinel-2 SR
function maskS2clouds(image) {
  var scl = image.select('SCL');
  // Keep: vegetation(4), bare soil(5), water(6) - mask clouds, shadows, snow
  var mask = scl.gte(4).and(scl.lte(6));
  return image.updateMask(mask);
}

// 3. Load Sentinel-2 Surface Reflectance (Level-2A)
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(nanningGeom)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 50))
  .map(maskS2clouds);

print('Sentinel-2 scenes:', s2.size());

// 4. Calculate NDVI (B8=NIR 10m, B4=Red 10m)
var addNDVI = function(image) {
  var ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI');
  return image.addBands(ndvi);
};

var s2NDVI = s2.map(addNDVI);

// 5. Summer median NDVI composite at 10m
var summerNDVI = s2NDVI.select('NDVI').median().clip(nanningGeom);

// 6. Export summer median NDVI at 10m
Export.image.toDrive({
  image: summerNDVI,
  description: 'Sentinel2_NDVI_summer_median_2019_10m',
  folder: 'Nanning_GreenParadox',
  region: nanningGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// 7. Export summer median NDVI resampled to 30m (comparable to Landsat)
Export.image.toDrive({
  image: summerNDVI,
  description: 'Sentinel2_NDVI_summer_median_2019_30m',
  folder: 'Nanning_GreenParadox',
  region: nanningGeom,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// 8. Export summer median NDVI resampled to 1km (match O3 grid)
var summerNDVI_1km = summerNDVI.reduceResolution({
  reducer: ee.Reducer.mean(),
  maxPixels: 12000
}).reproject({
  crs: 'EPSG:4326',
  scale: 1000
});

Export.image.toDrive({
  image: summerNDVI_1km,
  description: 'Sentinel2_NDVI_summer_median_2019_1km',
  folder: 'Nanning_GreenParadox',
  region: nanningGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

Map.centerObject(nanningGeom, 10);
Map.addLayer(summerNDVI, {min: 0, max: 0.8, palette: ['white', 'green', 'darkgreen']}, 'Summer NDVI S2');
