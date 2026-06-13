# -*- coding: utf-8 -*-
"""Utility to inspect administrative boundary shapefiles for Nanning."""
import os
import geopandas as gpd

BASE = u'E:\\南宁市街区尺度绿色悖论'
ADMIN_BASE = (u'E:\\全国省市县行政区划分shp数据\\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）'
              u'\\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）_shp格式')

provinces = gpd.read_file(os.path.join(ADMIN_BASE, u'省.shp'))
cities = gpd.read_file(os.path.join(ADMIN_BASE, u'市.shp'))
counties = gpd.read_file(os.path.join(ADMIN_BASE, u'县.shp'))

print('Province columns:', provinces.columns.tolist())
print('City columns:', cities.columns.tolist())
print('County columns:', counties.columns.tolist())

print('\nCities in Guangxi:', cities.loc[cities['省名'] == '广西壮族自治区', '市名'].unique())
print('\nCounties in Nanning:', counties.loc[counties['市名'] == '南宁市', '县名'].unique())
print('\nCounty categories in Nanning:', counties.loc[counties['市名'] == '南宁市', '县级'].unique())
