// ============================================================
// GEE Script 05: Building Height + DEM/SVF Proxy for Shanghai
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Data: ALOS World 3D (DEM 30m), Open Buildings (footprint)
//       GHSL Built-up Height (100m)
// ============================================================

// 1. Load study area
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// ============================================================
// A. GHSL Built-up Surface (GHS-BUILT-H R2023A) - 100m
//    Mean building height per grid cell
// ============================================================
var ghslH = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_H/2018')
  .select('built_height')
  .clip(roiGeom);

// Export 100m building height
Export.image.toDrive({
  image: ghslH,
  description: 'Shanghai_GHSL_BuildingHeight_100m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 100,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Aggregate to 1km: mean and std
var bhMean1km = ghslH
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('BH_Mean');

var bhStd1km = ghslH
  .reduceResolution({reducer: ee.Reducer.stdDev(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('BH_Std');

var bhMax1km = ghslH
  .reduceResolution({reducer: ee.Reducer.max(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('BH_Max');

var bhStack = bhMean1km.addBands(bhStd1km).addBands(bhMax1km);

Export.image.toDrive({
  image: bhStack,
  description: 'Shanghai_BuildingHeight_Stats_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// B. GHSL Built-up Surface Fraction (GHS-BUILT-S) - 100m -> 1km
//    Building density proxy
// ============================================================
var ghslS = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2020')
  .select('built_surface')
  .clip(roiGeom);

// Built-up fraction at 1km
var builtFrac = ghslS
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('Building_Density');

Export.image.toDrive({
  image: builtFrac,
  description: 'Shanghai_BuildingDensity_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// C. DEM (ALOS World 3D 30m) - for terrain + SVF proxy
// ============================================================
var dem = ee.ImageCollection('JAXA/ALOS/AW3D30/V3_2')
  .filterBounds(roiGeom)
  .select('DSM')
  .mosaic()
  .clip(roiGeom);

// Hillshade as rough SVF proxy (higher = more open sky)
var hillshade = ee.Terrain.hillshade(dem, 180, 45).rename('Hillshade');
var slope = ee.Terrain.slope(dem).rename('Slope');
var aspect = ee.Terrain.aspect(dem).rename('Aspect');

var terrainStack = dem.rename('DEM').addBands(hillshade).addBands(slope).addBands(aspect);

Export.image.toDrive({
  image: terrainStack,
  description: 'Shanghai_DEM_Terrain_30m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Aggregate DEM stats to 1km
var demMean1km = dem
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2000})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('DEM_Mean');

Export.image.toDrive({
  image: demMean1km,
  description: 'Shanghai_DEM_Mean_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// D. Google Open Buildings (footprint -> density at 1km)
// ============================================================
var buildings = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons')
  .filterBounds(roiGeom);

// Rasterize building count per 100m pixel
var buildingCount = buildings
  .reduceToImage({
    properties: ['confidence'],
    reducer: ee.Reducer.count()
  }).rename('building_count')
  .clip(roiGeom);

// Aggregate to 1km
var bldgCount1km = buildingCount
  .reduceResolution({reducer: ee.Reducer.sum(), maxPixels: 200})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('Building_Count');

Export.image.toDrive({
  image: bldgCount1km,
  description: 'Shanghai_OpenBuildings_Count_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring');
Map.addLayer(ghslH, {min: 0, max: 50, palette: ['white', 'orange', 'red']}, 'Building Height 100m');
Map.addLayer(builtFrac, {min: 0, max: 100, palette: ['white', 'gray', 'black']}, 'Building Density 1km');
Map.addLayer(dem, {min: 0, max: 30, palette: ['green', 'yellow', 'brown']}, 'DEM 30m');
