# -*- coding: utf-8 -*-
"""
Crop right column from a 3x2 panel figure and relabel left panels as (a), (b), (c).
Input: E:\\南宁市街区尺度绿色悖论\\data\\figures\\nanning_shap_feature_importance_combined.png
Output: overwrite the same PNG with left column only and updated labels.
"""
import os
from PIL import Image, ImageDraw, ImageFont

IN_PATH = r"E:\\南宁市街区尺度绿色悖论\\data\\figures\\nanning_shap_feature_importance_combined.png"
OUT_PATH = IN_PATH  # overwrite

# Load image
img = Image.open(IN_PATH).convert('RGBA')
W, H = img.size

# Crop left half (remove right column panels b/d/f)
left = img.crop((0, 0, W // 2, H))
W2, H2 = left.size

# Prepare drawing
draw = ImageDraw.Draw(left)

# Try to load Times New Roman; fallback to default
font = None
candidates = [
    r"C:\\Windows\\Fonts\\times.ttf",
    r"C:\\Windows\\Fonts\\Times.ttf",
    r"C:\\Windows\\Fonts\\timesnewroman.ttf",
    r"C:\\Windows\\Fonts\\Times New Roman.ttf",
    r"C:\\Windows\\Fonts\\timesbd.ttf",
]
for fp in candidates:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, size=28)  # ~11pt at 300 dpi for typical figure scale
            break
        except Exception:
            font = None

if font is None:
    font = ImageFont.load_default()

# Relabel panels: (a), (b), (c) for rows top to bottom
labels = ['(a)', '(b)', '(c)']
margin_x = int(0.02 * W2)
row_h = H2 // 3

for i, lab in enumerate(labels):
    # Approximate top-left anchor for each row
    x = margin_x
    y = int(i * row_h + 0.03 * H2)
    # Measure text size
    # Compute text bounding box for size
    bbox = draw.textbbox((0, 0), lab, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    # Draw white rectangle to cover any existing label
    pad_x, pad_y = 6, 4
    rect = [x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y]
    draw.rectangle(rect, fill=(255, 255, 255, 255))
    # Draw black text
    draw.text((x, y), lab, fill=(0, 0, 0), font=font)

# Save (overwrite)
left.save(OUT_PATH)
print('Saved updated figure to:', OUT_PATH)
