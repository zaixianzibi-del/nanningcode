# -*- coding: utf-8 -*-
"""
Remove (b), (d), (f) labels from right column of backup figure.
Keep left column (a), (c), (e) unchanged.
Input: E:\\南宁市街区尺度绿色悖论\\data\\figures\\图片1.png
Output: E:\\南宁市街区尺度绿色悖论\\data\\figures\\nanning_shap_feature_importance_combined.png
"""
from PIL import Image, ImageDraw
import os

IN_PATH = r"E:\南宁市街区尺度绿色悖论\data\figures\图片1.png"
OUT_PATH = r"E:\南宁市街区尺度绿色悖论\data\figures\nanning_shap_feature_importance_combined.png"

# Load image
img = Image.open(IN_PATH).convert('RGBA')
W, H = img.size
print("Original image size: {}x{}".format(W, H))

# Create a copy to draw on
img_edited = img.copy()
draw = ImageDraw.Draw(img_edited)

# Right column starts at W//2
# (b) is at top-right, (d) is at middle-right, (f) is at bottom-right
# Each row is approximately H//3 tall

# Approximate positions of (b), (d), (f) labels
# They are at the top-left of each right panel
right_col_start = W // 2
row_height = H // 3

# Define regions to white out (cover the labels)
# (b) label region (top-right)
x1_b = right_col_start + int(0.02 * W)
y1_b = int(0.01 * H)
x2_b = right_col_start + int(0.15 * W)
y2_b = int(0.08 * H)

# (d) label region (middle-right)
x1_d = right_col_start + int(0.02 * W)
y1_d = row_height + int(0.01 * H)
x2_d = right_col_start + int(0.15 * W)
y2_d = row_height + int(0.08 * H)

# (f) label region (bottom-right)
x1_f = right_col_start + int(0.02 * W)
y1_f = 2 * row_height + int(0.01 * H)
x2_f = right_col_start + int(0.15 * W)
y2_f = 2 * row_height + int(0.08 * H)

# Draw white rectangles to cover the labels
draw.rectangle([x1_b, y1_b, x2_b, y2_b], fill=(255, 255, 255, 255))
draw.rectangle([x1_d, y1_d, x2_d, y2_d], fill=(255, 255, 255, 255))
draw.rectangle([x1_f, y1_f, x2_f, y2_f], fill=(255, 255, 255, 255))

# Save
img_edited.save(OUT_PATH)
print("Saved to: " + OUT_PATH)
print("Removed (b), (d), (f) labels from right column")
