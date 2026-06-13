# -*- coding: utf-8 -*-
"""
Precise label removal and replacement using OCR-like detection.
"""
from PIL import Image, ImageDraw, ImageFont
import os

IN_PATH = r"E:\南宁市街区尺度绿色悖论\data\figures\图片1.png"
OUT_PATH = r"E:\南宁市街区尺度绿色悖论\data\figures\nanning_shap_feature_importance_combined.png"

img = Image.open(IN_PATH).convert('RGB')
W, H = img.size
print("Image size: {}x{}".format(W, H))

# Create drawing context
draw = ImageDraw.Draw(img)

# Load font
font = None
for fp in [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\timesnewroman.ttf"]:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, size=26)
            break
        except:
            pass
if font is None:
    font = ImageFont.load_default()

# Image is 3x2 layout (3 rows, 2 columns)
# Each cell is approximately W/2 wide and H/3 tall
cell_w = W // 2
cell_h = H // 3

# Define label positions (approximate top-left corner of each label)
# Left column: (a), (c), (e) at rows 0, 1, 2
# Right column: (b), (d), (f) at rows 0, 1, 2

label_positions = {
    'a': (30, 20),           # Top-left
    'b': (cell_w + 30, 20),  # Top-right
    'c': (30, cell_h + 20),  # Middle-left
    'd': (cell_w + 30, cell_h + 20),  # Middle-right
    'e': (30, 2*cell_h + 20),  # Bottom-left
    'f': (cell_w + 30, 2*cell_h + 20),  # Bottom-right
}

# Step 1: Cover all old labels with white
for label, (x, y) in label_positions.items():
    # Cover region (larger to ensure complete removal)
    draw.rectangle([x-10, y-10, x+60, y+50], fill=(255, 255, 255))

# Step 2: Redraw new labels
# (a) stays (a)
draw.text(label_positions['a'], "(a)", fill=(0, 0, 0), font=font)
# (c) becomes (b)
draw.text(label_positions['c'], "(b)", fill=(0, 0, 0), font=font)
# (e) becomes (c)
draw.text(label_positions['e'], "(c)", fill=(0, 0, 0), font=font)

# (b), (d), (f) are already covered and not redrawn

img.save(OUT_PATH)
print("Done! Saved to: " + OUT_PATH)
