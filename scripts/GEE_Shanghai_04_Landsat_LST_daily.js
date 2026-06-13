// ============================================================
// GEE Script 04: Export Landsat 8 Daily LST (30m) for Shanghai
// 2019 JJA (June-August), per-scene export
// Output: CSV table (grid_id × date × LST_30m)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// ============================================================

// 1. Study area & grid
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// 2. Create 1km grid (same as MODIS script)
var proj = ee.Projection('EPSG:4326').atScale(1000);
var grid = roi.geometry().coveringGrid(proj);
grid = grid.map(function(f) {
  var centroid = f.geometry().centroid(1);
  return f.set({
    'lon': centroid.coordinates().get(0),
    'lat': centroid.coordinates().get(1)
  });
});
print('Grid cells:', grid.size());

// 3. Landsat 8 Collection 2 Level 2 Surface Temperature
var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom);

print('Raw Landsat 8 scenes:', l8.size());

// 4. Cloud mask using QA_PIXEL
var maskClouds = function(image) {
  var qa = image.select('QA_PIXEL');
  // Bit 3: cloud, Bit 4: cloud shadow, Bit 5: snow
  var cloudBit = 1 << 3;
  var shadowBit = 1 << 4;
  var mask = qa.bitwiseAnd(cloudBit).eq(0)
    .and(qa.bitwiseAnd(shadowBit).eq(0));
  return image.updateMask(mask);
};

// 5. Convert ST_B10 to Celsius
// Collection 2 Level 2: ST_B10 scale=0.00341802, offset=149.0 → Kelvin
var processLST = function(image) {
  var lst = image.select('ST_B10')
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename('LST_30m');
  
  // Filter unreasonable values
  lst = lst.updateMask(lst.gt(10).and(lst.lt(70)));
  
  return lst
    .set('date', image.date().format('YYYY-MM-dd'))
    .set('scene_id', image.get('system:index'))
    .copyProperties(image, ['system:time_start']);
};

var lstDaily = l8.map(maskClouds).map(processLST);

// Filter scenes with sufficient valid pixels
var lstFiltered = lstDaily.map(function(image) {
  var valid = image.reduceRegion({
    reducer: ee.Reducer.count(),
    geometry: roiGeom,
    scale: 30,
    maxPixels: 1e9
  });
  return image.set('valid_pixels', valid.get('LST_30m'));
}).filter(ee.Filter.gt('valid_pixels', 10000));

print('Scenes after cloud filter:', lstFiltered.size());

// Print each scene's date and valid pixel count
var sceneList = lstFiltered.aggregate_array('date');
var pixelList = lstFiltered.aggregate_array('valid_pixels');
print('Scene dates:', sceneList);
print('Valid pixels per scene:', pixelList);

// 6. Extract LST per 1km grid cell (mean of 30m pixels)
var extractLST = function(image) {
  var date = image.get('date');
  var reduced = image.reduceRegions({
    collection: grid,
    reducer: ee.Reducer.mean().combine(
      ee.Reducer.stdDev(), '', true
    ).combine(
      ee.Reducer.count(), '', true
    ),
    scale: 30,
    crs: 'EPSG:4326'
  });
  return reduced.map(function(f) {
    return f.set('date', date);
  });
};

var results = lstFiltered.map(extractLST).flatten();

// Filter: require at least 100 valid 30m pixels per grid cell (~10% of 1km²)
results = results.filter(ee.Filter.notNull(['mean']))
  .filter(ee.Filter.gt('count', 100));

print('Total observations:', results.size());

// 7. Export
Export.table.toDrive({
  collection: results,
  description: 'Shanghai_Landsat8_LST_daily_2019JJA',
  folder: 'Shanghai_GreenParadox',
  fileNamePrefix: 'Shanghai_Landsat8_LST_daily_2019JJA',
  fileFormat: 'CSV',
  selectors: ['lon', 'lat', 'date', 'mean', 'stdDev', 'count']
});

// 8. Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Study Area');

// Show first valid scene
var firstScene = ee.Image(lstFiltered.first());
Map.addLayer(firstScene.clip(roiGeom),
  {min: 25, max: 55, palette: ['blue', 'cyan', 'yellow', 'orange', 'red']},
  'First Scene LST (30m)');

// Show grid
Map.addLayer(grid, {color: '0000FF'}, 'Grid 1km', false);
