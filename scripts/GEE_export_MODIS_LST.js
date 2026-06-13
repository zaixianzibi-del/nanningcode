// ============================================
// GEE Script: Export MODIS MYD11A1 Daily Afternoon LST for China (2019 Summer)
// Purpose: Calculate city-level summer mean afternoon LST for all Chinese cities
// ============================================

// 1. Define study area - simple China bounding box to avoid GEE payload limit
var chinaRegion = ee.Geometry.Rectangle([73, 18, 135, 54], null, false);

// 2. Load MODIS Aqua Daily LST (MYD11A1) - Aqua overpass ~13:30 local time (afternoon)
var modisLST = ee.ImageCollection('MODIS/061/MYD11A1')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(chinaRegion)
  .select(['LST_Day_1km', 'QC_Day']);

// 3. Convert LST from Kelvin*0.02 to Celsius
var toCelsius = function(image) {
  var lst = image.select('LST_Day_1km')
    .multiply(0.02)
    .subtract(273.15)
    .rename('LST_Day_C');
  return image.addBands(lst).copyProperties(image, ['system:time_start']);
};

var modisLST_C = modisLST.map(toCelsius);

// 4. Calculate summer mean LST for entire China
var summerMeanLST = modisLST_C.select('LST_Day_C').mean().clip(chinaRegion);

// 5. Export summer mean LST (full China)
Export.image.toDrive({
  image: summerMeanLST,
  description: 'MODIS_LST_summer_mean_2019_China',
  folder: 'China_GreenParadox',
  region: chinaRegion,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// 6. Export daily LST by month (multi-band images)
// June
var june = modisLST_C.filterDate('2019-06-01', '2019-07-01').select('LST_Day_C');
var juneStack = june.toBands().clip(chinaRegion);
Export.image.toDrive({
  image: juneStack,
  description: 'MODIS_LST_daily_201906_China',
  folder: 'China_GreenParadox',
  region: chinaRegion,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// July
var july = modisLST_C.filterDate('2019-07-01', '2019-08-01').select('LST_Day_C');
var julyStack = july.toBands().clip(chinaRegion);
Export.image.toDrive({
  image: julyStack,
  description: 'MODIS_LST_daily_201907_China',
  folder: 'China_GreenParadox',
  region: chinaRegion,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// August
var aug = modisLST_C.filterDate('2019-08-01', '2019-09-01').select('LST_Day_C');
var augStack = aug.toBands().clip(chinaRegion);
Export.image.toDrive({
  image: augStack,
  description: 'MODIS_LST_daily_201908_China',
  folder: 'China_GreenParadox',
  region: chinaRegion,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

print('MODIS LST collection size:', modisLST.size());
print('Summer mean LST preview:', summerMeanLST);
Map.centerObject(chinaRegion, 4);
Map.addLayer(summerMeanLST, {min: 20, max: 50, palette: ['blue', 'yellow', 'red']}, 'Summer Mean LST China');
