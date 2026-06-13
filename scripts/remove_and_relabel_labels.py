# -*- coding: utf-8 -*-
"""
Remove (b), (d), (f) labels from right column and relabel (a), (c), (e) as (a), (b), (c).
Input: E:\\南宁市街区尺度绿色悖论\\data\\figures\\图片1.png
Output: E:\\南宁市街区尺度绿色悖论\\data\\figures\\nanning_shap_feature_importance_combined.png
"""
from PIL import Image, ImageDraw, ImageFont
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

# Load Times New Roman font for relabeling
font = None
candidates = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\Times.ttf",
    r"C:\Windows\Fonts\timesnewroman.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
]
for fp in candidates:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, size=28)
            break
        except Exception:
            font = None

if font is None:
    font = ImageFont.load_default()

# Right column starts at W//2
right_col_start = W // 2
row_height = H // 3

# ===== REMOVE (b), (d), (f) labels from right column =====
# Cover larger regions to ensure complete removal
# (b) label region (top-right)
draw.rectangle([right_col_start + 10, 10, right_col_start + 100, 80], fill=(255, 255, 255, 255))

# (d) label region (middle-right)
draw.rectangle([right_col_start + 10, row_height + 10, right_col_start + 100, row_height + 80], fill=(255, 255, 255, 255))

# (f) label region (bottom-right)
draw.rectangle([right_col_start + 10, 2 * row_height + 10, right_col_start + 100, 2 * row_height + 80], fill=(255, 255, 255, 255))

# ===== RELABEL (a), (c), (e) as (a), (b), (c) =====
# Find and replace (a), (c), (e) with (a), (b), (c)
# Approximate positions of left column labels

# (a) label - keep as (a) at top-left
# Position: approximately 20 pixels from left, 15 pixels from top
x_a = 20
y_a = 15
# Cover old label
draw.rectangle([x_a - 5, y_a - 5, x_a + 50, y_a + 40], fill=(255, 255, 255, 255))
# Draw new label
draw.text((x_a, y_a), "(a)", fill=(0, 0, 0), font=font)

# (c) label - change to (b) at middle-left
x_c = 20
y_c = row_height + 15
# Cover old label
draw.rectangle([x_c - 5, y_c - 5, x_c + 50, y_c + 40], fill=(255, 255, 255, 255))
# Draw new label
draw.text((x_c, y_c), "(b)", fill=(0, 0, 0), font=font)

# (e) label - change to (c) at bottom-left
x_e = 20
y_e = 2 * row_height + 15
# Cover old label
draw.rectangle([x_e - 5, y_e - 5, x_e + 50, y_e + 40], fill=(255, 255, 255, 255))
# Draw new label
draw.text((x_e, y_e), "(c)", fill=(0, 0, 0), font=font)

# Save
img_edited.save(OUT_PATH)
print("Saved to: " + OUT_PATH)
print("Removed (b), (d), (f) labels from right column")
print("Relabeled (a), (c), (e) as (a), (b), (c)")
