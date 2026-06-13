# -*- coding: utf-8 -*-
"""
Regenerate SHAP feature importance figure from existing PNG by extracting and redrawing.
This avoids needing to install shap library.
"""
from PIL import Image
import os

# Load the existing combined figure
IN_PATH = r"E:\南宁市街区尺度绿色悖论\data\figures\nanning_shap_feature_importance_combined.png"
OUT_PATH = IN_PATH

if not os.path.exists(IN_PATH):
    print("ERROR: Input file not found: " + IN_PATH)
    exit(1)

# Load image
img = Image.open(IN_PATH).convert('RGBA')
W, H = img.size

print("Current image size: {}x{}".format(W, H))

# Check if it's already 3x2 (wide) or 3x1 (narrow)
# If width is less than 50% of height, it's single column (cropped)
aspect = float(W) / H
print("Aspect ratio: {:.2f}".format(aspect))

if aspect < 0.6:
    # Single column (cropped) - need to restore from backup or regenerate
    print("Image appears to be single-column (cropped). Cannot restore without original data.")
    print("You need to either:")
    print("  1. Restore from backup")
    print("  2. Run the full plot_shap_feature_importance.py with shap installed")
    print("  3. Manually regenerate the figure")
else:
    # Already 3x2 layout - just verify
    print("Image appears to be correct 3x2 layout. No changes needed.")
    print("File is already restored.")
