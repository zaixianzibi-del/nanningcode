// ============================================================
// GEE Script 04: ERA5-Land Hourly Meteorology for Shanghai (2019 JJA)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Variables: T2m, Solar Radiation, RH, Wind (u/v), BLH
// Resolution: ~11km (ERA5-Land) / ~31km (ERA5 for BLH)
// ============================================================

// 1. Load study area (buffer slightly for ERA5 coarse grid)
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();
var roiBuffered = roiGeom.buffer(15000); // 15km buffer for coarse ERA5

// ============================================================
// A. ERA5-Land Hourly (~11km): T2m, dewpoint, u/v wind, radiation
// ============================================================
var era5land = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiBuffered)
  .select([
    'temperature_2m',                    // T2m (K)
    'dewpoint_temperature_2m',           // Td (K), for RH calc
    'u_component_of_wind_10m',           // u10 (m/s)
    'v_component_of_wind_10m',           // v10 (m/s)
    'surface_solar_radiation_downwards'  // SSRD (J/m2, cumulative)
  ]);

print('ERA5-Land scenes:', era5land.size());

// Process: convert units + compute derived variables
var processERA5 = function(image) {
  var t2m_C = image.select('temperature_2m').subtract(273.15).rename('T2m_C');
  var td_C = image.select('dewpoint_temperature_2m').subtract(273.15).rename('Td_C');
  
  // Relative humidity from T and Td (Magnus formula)
  var a = ee.Number(17.625);
  var b = ee.Number(243.04);
  var rh = td_C.expression(
    '100 * exp((A * Td) / (B + Td)) / exp((A * T) / (B + T))',
    {A: a, B: b, T: t2m_C, Td: td_C}
  ).rename('RH');
  
  // Wind speed
  var u = image.select('u_component_of_wind_10m');
  var v = image.select('v_component_of_wind_10m');
  var ws = u.pow(2).add(v.pow(2)).sqrt().rename('Wind_Speed');
  
  // Wind direction (degrees, meteorological convention)
  var wd = u.atan2(v).multiply(180 / Math.PI).add(180).mod(360).rename('Wind_Dir');
  
  // Solar radiation (J/m2 -> W/m2, assuming hourly accumulation)
  var ssrd = image.select('surface_solar_radiation_downwards')
    .divide(3600).rename('Solar_Rad_Wm2');
  
  return t2m_C.addBands(rh).addBands(ws).addBands(wd).addBands(ssrd)
    .addBands(u.rename('U10')).addBands(v.rename('V10'))
    .copyProperties(image, ['system:time_start']);
};

var era5proc = era5land.map(processERA5);

// ---- Export monthly hourly stacks ----
// Due to GEE export limits, export daily means per month instead

// Function: daily mean from hourly
var dailyMean = function(date) {
  date = ee.Date(date);
  var dayImgs = era5proc.filterDate(date, date.advance(1, 'day'));
  return dayImgs.mean()
    .set('system:time_start', date.millis())
    .set('date', date.format('yyyyMMdd'));
};

// Generate daily date list for JJA 2019
var startDate = ee.Date('2019-06-01');
var nDays = ee.Date('2019-09-01').difference(startDate, 'day');
var dateList = ee.List.sequence(0, nDays.subtract(1)).map(function(n) {
  return startDate.advance(n, 'day');
});

var dailyCol = ee.ImageCollection(dateList.map(dailyMean));

// Export daily means by month
// June
var junDaily = dailyCol.filterDate('2019-06-01', '2019-07-01')
  .select(['T2m_C', 'RH', 'Wind_Speed', 'Wind_Dir', 'Solar_Rad_Wm2']);
Export.image.toDrive({
  image: junDaily.toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5Land_daily_201906',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 11132,  // ERA5-Land native ~0.1 deg
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// July
var julDaily = dailyCol.filterDate('2019-07-01', '2019-08-01')
  .select(['T2m_C', 'RH', 'Wind_Speed', 'Wind_Dir', 'Solar_Rad_Wm2']);
Export.image.toDrive({
  image: julDaily.toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5Land_daily_201907',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 11132,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// August
var augDaily = dailyCol.filterDate('2019-08-01', '2019-09-01')
  .select(['T2m_C', 'RH', 'Wind_Speed', 'Wind_Dir', 'Solar_Rad_Wm2']);
Export.image.toDrive({
  image: augDaily.toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5Land_daily_201908',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 11132,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Summer mean for quick check
var summerMean = era5proc.select(['T2m_C', 'RH', 'Wind_Speed', 'Solar_Rad_Wm2']).mean().clip(roiBuffered);
Export.image.toDrive({
  image: summerMean,
  description: 'Shanghai_ERA5Land_summer_mean_2019',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 11132,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// B. ERA5 Hourly (~31km): Boundary Layer Height (not in ERA5-Land)
// ============================================================
var era5 = ee.ImageCollection('ECMWF/ERA5/HOURLY')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiBuffered)
  .select('boundary_layer_height');

// Daily mean BLH
var dailyBLH = function(date) {
  date = ee.Date(date);
  return era5.filterDate(date, date.advance(1, 'day')).mean()
    .rename('BLH')
    .set('system:time_start', date.millis());
};
var blhDaily = ee.ImageCollection(dateList.map(dailyBLH));

// June
Export.image.toDrive({
  image: blhDaily.filterDate('2019-06-01', '2019-07-01').toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5_BLH_daily_201906',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 27830,  // ERA5 ~0.25 deg
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// July
Export.image.toDrive({
  image: blhDaily.filterDate('2019-07-01', '2019-08-01').toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5_BLH_daily_201907',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 27830,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// August
Export.image.toDrive({
  image: blhDaily.filterDate('2019-08-01', '2019-09-01').toBands().clip(roiBuffered),
  description: 'Shanghai_ERA5_BLH_daily_201908',
  folder: 'Shanghai_GreenParadox',
  region: roiBuffered,
  scale: 27830,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring');
Map.addLayer(summerMean.select('T2m_C'), 
  {min: 26, max: 34, palette: ['blue', 'yellow', 'red']}, 'Summer Mean T2m');
Map.addLayer(summerMean.select('Wind_Speed'),
  {min: 1, max: 5, palette: ['white', 'cyan', 'blue']}, 'Summer Mean Wind');
