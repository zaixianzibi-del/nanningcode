// ============================================================
// GEE Script 06: Nighttime Lights + Population for Shanghai
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Supplementary variables: NTL as urbanization/activity proxy,
// Population density as exposure weight
// ============================================================

// 1. Load study area
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// ============================================================
// A. VIIRS Nighttime Lights (500m monthly)
// ============================================================
var ntl = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2019-06-01', '2019-09-01')
  .filterBounds(roiGeom)
  .select('avg_rad');

var ntlMean = ntl.mean().clip(roiGeom).rename('NTL');

Export.image.toDrive({
  image: ntlMean,
  description: 'Shanghai_VIIRS_NTL_summer_2019',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 500,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// NTL at 1km
var ntl1km = ntlMean
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 100})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('NTL_1km');

Export.image.toDrive({
  image: ntl1km,
  description: 'Shanghai_NTL_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// B. WorldPop Population Density (100m, 2019)
// ============================================================
var pop = ee.ImageCollection('WorldPop/GP/100m/pop')
  .filter(ee.Filter.eq('country', 'CHN'))
  .filter(ee.Filter.eq('year', 2019))
  .first()
  .clip(roiGeom)
  .rename('Pop_Density');

Export.image.toDrive({
  image: pop,
  description: 'Shanghai_WorldPop_2019_100m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 100,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Population at 1km (sum)
var pop1km = pop
  .reduceResolution({reducer: ee.Reducer.sum(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('Pop_Count_1km');

Export.image.toDrive({
  image: pop1km,
  description: 'Shanghai_Population_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring');
Map.addLayer(ntlMean, {min: 0, max: 60, palette: ['black', 'yellow', 'white']}, 'NTL 2019');
Map.addLayer(pop, {min: 0, max: 500, palette: ['white', 'orange', 'red']}, 'Population 100m');
