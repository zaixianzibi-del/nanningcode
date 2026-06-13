// ============================================================
// GEE Script 03: Land Cover for Shanghai (ESA WorldCover 10m + CLCD 30m)
// Asset: projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei
// Exports: 10m ESA WorldCover, 1km fractional cover by type
// ============================================================

// 1. Load study area
var roi = ee.FeatureCollection('projects/rare-gist-477914-b8/assets/shanghaiwaihuanyinei');
var roiGeom = roi.geometry();

// ============================================================
// Option A: ESA WorldCover 2020 (10m, closest year with 10m)
// Classes: 10=Tree, 20=Shrub, 30=Grassland, 40=Cropland,
//          50=Built-up, 60=Bare, 80=Water, 90=Wetland, 95=Mangrove
// ============================================================
var esa = ee.ImageCollection('ESA/WorldCover/v200')
  .first()
  .clip(roiGeom);

// Export raw 10m land cover
Export.image.toDrive({
  image: esa,
  description: 'Shanghai_ESA_WorldCover_2020_10m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Compute fractional cover at 1km for key types
var treeFlag = esa.eq(10).rename('tree');
var shrubFlag = esa.eq(20).rename('shrub');
var grassFlag = esa.eq(30).rename('grass');
var builtFlag = esa.eq(50).rename('built');
var waterFlag = esa.eq(80).rename('water');
var cropFlag = esa.eq(40).rename('crop');

var allFlags = treeFlag.addBands(shrubFlag)
  .addBands(grassFlag).addBands(builtFlag)
  .addBands(waterFlag).addBands(cropFlag);

// Aggregate to 1km fraction
var frac1km = allFlags
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 12000})
  .reproject({crs: 'EPSG:4326', scale: 1000});

Export.image.toDrive({
  image: frac1km,
  description: 'Shanghai_LandCover_Fraction_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Green fraction (tree + shrub + grass) at 1km
var greenFlag = esa.eq(10).or(esa.eq(20)).or(esa.eq(30)).rename('green');
var greenFrac = greenFlag
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 12000})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('Green_Fraction');

Export.image.toDrive({
  image: greenFrac,
  description: 'Shanghai_Green_Fraction_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Impervious fraction (built-up) at 1km
var impFrac = builtFlag
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 12000})
  .reproject({crs: 'EPSG:4326', scale: 1000})
  .rename('Impervious_Fraction');

Export.image.toDrive({
  image: impFrac,
  description: 'Shanghai_Impervious_Fraction_1km',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 1000,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// ============================================================
// Option B: CLCD v01 2019 (30m, Yang & Huang)
// Available on GEE as: projects/sat-io/open-datasets/CLCD
// Classes: 1=Cropland, 2=Forest, 3=Shrub, 4=Grassland,
//          5=Water, 6=Snow, 7=Barren, 8=Impervious, 9=Wetland
// ============================================================
var clcd = ee.ImageCollection('projects/sat-io/open-datasets/CLCD')
  .filter(ee.Filter.eq('year', 2019))
  .first()
  .clip(roiGeom);

Export.image.toDrive({
  image: clcd,
  description: 'Shanghai_CLCD_2019_30m',
  folder: 'Shanghai_GreenParadox',
  region: roiGeom,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e10
});

// Visualization
Map.centerObject(roiGeom, 11);
Map.addLayer(roi, {color: 'red'}, 'Outer Ring');
Map.addLayer(esa, {}, 'ESA WorldCover 10m');
Map.addLayer(greenFrac, {min: 0, max: 0.5, palette: ['white', 'green']}, 'Green Fraction 1km');
Map.addLayer(impFrac, {min: 0, max: 1, palette: ['white', 'gray', 'black']}, 'Impervious Fraction 1km');
