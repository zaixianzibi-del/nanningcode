// ============================================================
// GEE Script 03: Export MODIS Aqua Daily LST for Shanghai
// 2019 JJA (June-August), afternoon overpass (~13:30 local)
// Output: CSV table (grid_id × date × LST)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// ============================================================

// 1. Study area & grid
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// 2. Create 1km grid (matching Python grid)
var proj = ee.Projection('EPSG:4326').atScale(1000);
var grid = roi.geometry().coveringGrid(proj);

// Add centroid lon/lat for identification
grid = grid.map(function(f) {
  var centroid = f.geometry().centroid(1);
  return f.set({
    'lon': centroid.coordinates().get(0),
    'lat': centroid.coordinates().get(1)
  });
});

// 3. MODIS Aqua LST daily (MYD11A1, 1km, overpass ~13:30)
var modisLST = ee.ImageCollection('MODIS/061/MYD11A1')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom)
  .select(['LST_Day_1km', 'QC_Day']);

print('MODIS daily scenes:', modisLST.size());

// 4. QC filter + K to Celsius
var processLST = function(image) {
  var qc = image.select('QC_Day');
  var qaMask = qc.bitwiseAnd(3).lte(1);  // bits 0-1: 00=good, 01=other quality
  var lst = image.select('LST_Day_1km')
    .multiply(0.02)
    .subtract(273.15)
    .rename('LST');
  return lst.updateMask(qaMask)
    .set('date', image.date().format('YYYY-MM-dd'))
    .copyProperties(image, ['system:time_start']);
};

var lstDaily = modisLST.map(processLST);

// 5. Extract daily LST per grid cell -> export as CSV
//    Use reduceRegions for each image
var extractLST = function(image) {
  var date = image.get('date');
  var reduced = image.reduceRegions({
    collection: grid,
    reducer: ee.Reducer.mean(),
    scale: 1000,
    crs: 'EPSG:4326'
  });
  return reduced.map(function(f) {
    return f.set('date', date);
  });
};

var results = lstDaily.map(extractLST).flatten();

// Filter out null LST
results = results.filter(ee.Filter.notNull(['mean']));
print('Total observations:', results.size());

// 6. Export to Drive as CSV
Export.table.toDrive({
  collection: results,
  description: 'Shanghai_MODIS_LST_daily_2019JJA',
  folder: 'Shanghai_GreenParadox',
  fileNamePrefix: 'Shanghai_MODIS_LST_daily_2019JJA',
  fileFormat: 'CSV',
  selectors: ['lon', 'lat', 'date', 'mean']
});

// 7. Also export each month separately (in case file too large)
var months = [
  {start: '2019-06-01', end: '2019-07-01', name: 'Jun'},
  {start: '2019-07-01', end: '2019-08-01', name: 'Jul'},
  {start: '2019-08-01', end: '2019-09-01', name: 'Aug'}
];

months.forEach(function(m) {
  var subset = lstDaily.filterDate(m.start, m.end);
  var res = subset.map(extractLST).flatten();
  res = res.filter(ee.Filter.notNull(['mean']));
  
  Export.table.toDrive({
    collection: res,
    description: 'Shanghai_MODIS_LST_daily_2019_' + m.name,
    folder: 'Shanghai_GreenParadox',
    fileNamePrefix: 'Shanghai_MODIS_LST_daily_2019_' + m.name,
    fileFormat: 'CSV',
    selectors: ['lon', 'lat', 'date', 'mean']
  });
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Study Area');
Map.addLayer(lstDaily.first().clip(roiGeom),
  {min: 25, max: 50, palette: ['blue', 'yellow', 'red']},
  'First Day LST');
