# -*- coding: utf-8 -*-
"""
Block typology classification + NDVI marginal effects by type
4 types: High-ventilation Open, Mid-density Mixed, High-density Low-vent, Traffic Corridor
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9

# ===========================================================
# 1. Load & classify
# ===========================================================
df = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')
df = df.dropna(subset=['NDVI_Mean', 'VPI', 'Building_Density', 'Building_Height_Mean',
                       'Major_Road_Density', 'Heat_Anomaly', 'O3_Anomaly', 'CEI'])

# Thresholds (based on quantiles)
vpi_high = df['VPI'].quantile(0.67)
vpi_low = df['VPI'].quantile(0.33)
bd_high = df['Building_Density'].quantile(0.67)
road_high = df['Major_Road_Density'].quantile(0.75)

def classify(row):
    # Priority: Traffic Corridor first (road-dominated)
    if row['Major_Road_Density'] >= road_high and row['Impervious_Frac'] >= 0.70:
        return 'Traffic Corridor'
    # High ventilation, open
    if row['VPI'] >= vpi_high:
        return 'High-vent Open'
    # High density, low ventilation
    if row['VPI'] <= vpi_low:
        return 'High-density Low-vent'
    # Mid
    return 'Mid-density Mixed'

df['Typology'] = df.apply(classify, axis=1)

# Report
print('='*60)
print('Block Typology Classification')
print('='*60)
type_order = ['High-vent Open', 'Mid-density Mixed', 'High-density Low-vent', 'Traffic Corridor']
for t in type_order:
    sub = df[df['Typology'] == t]
    print('\n{} (N={}):'.format(t, len(sub)))
    for col in ['VPI', 'Building_Density', 'Building_Height_Mean', 'Major_Road_Density',
                'NDVI_Mean', 'Heat_Anomaly', 'O3_Anomaly', 'CEI']:
        print('  {:25s} mean={:7.3f}  std={:7.3f}'.format(col, sub[col].mean(), sub[col].std()))

# ===========================================================
# 2. Marginal effect of NDVI per typology (simple OLS: Y = a + b*NDVI)
# ===========================================================
print('\n' + '='*60)
print('NDVI Marginal Effects by Typology')
print('='*60)

targets = ['Heat_Anomaly', 'O3_Anomaly', 'CEI']
results = []

for t in type_order:
    sub = df[df['Typology'] == t]
    n = len(sub)
    for target in targets:
        x = sub['NDVI_Mean'].values
        y = sub[target].values
        slope, intercept, r_value, p_value, std_err = scipy_stats.linregress(x, y)
        results.append({
            'Typology': t, 'Target': target, 'N': n,
            'Slope': slope, 'SE': std_err, 'p': p_value,
            'R2': r_value**2, 'r': r_value,
        })
        sig = '***' if p_value < 0.001 else ('**' if p_value < 0.01 else ('*' if p_value < 0.05 else ''))
        print('  {:25s} -> {:15s}  b={:7.3f} (SE={:.3f})  p={:.4f} {} R2={:.3f}'.format(
            t, target, slope, std_err, p_value, sig, r_value**2))

res_df = pd.DataFrame(results)

# ===========================================================
# 3. Figure: 2x2 layout
# ===========================================================
fig, axes = plt.subplots(2, 2, figsize=(7.08, 6.5))

type_colors = {
    'High-vent Open': '#2196F3',
    'Mid-density Mixed': '#9E9E9E',
    'High-density Low-vent': '#F44336',
    'Traffic Corridor': '#FF9800',
}
type_markers = {
    'High-vent Open': 'o',
    'Mid-density Mixed': 's',
    'High-density Low-vent': '^',
    'Traffic Corridor': 'D',
}

# (a) Typology scatter on VPI vs Building_Density
ax = axes[0, 0]
for t in type_order:
    sub = df[df['Typology'] == t]
    ax.scatter(sub['Building_Density'], sub['VPI'], c=type_colors[t],
              marker=type_markers[t], s=12, alpha=0.5, label='{} (N={})'.format(t, len(sub)),
              edgecolors='none', rasterized=True)
ax.set_xlabel('Building Density')
ax.set_ylabel('VPI (m/s)')
ax.set_title('(a) Block Typology', fontweight='bold')
ax.legend(loc='upper right', markerscale=1.5, framealpha=0.9)

# (b)(c)(d) Marginal effects
for idx, target in enumerate(targets):
    ax = axes[(idx + 1) // 2, (idx + 1) % 2]
    
    for t in type_order:
        sub = df[df['Typology'] == t]
        x = sub['NDVI_Mean'].values
        y = sub[target].values
        
        # Scatter
        ax.scatter(x, y, c=type_colors[t], marker=type_markers[t],
                  s=8, alpha=0.25, edgecolors='none', rasterized=True)
        
        # Regression line
        slope, intercept, r_val, p_val, se = scipy_stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 50)
        y_line = intercept + slope * x_line
        sig_label = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        ax.plot(x_line, y_line, color=type_colors[t], linewidth=2, alpha=0.9,
               label='{}: b={:.2f}{}'.format(t.split()[0], slope, sig_label))
    
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_xlabel('NDVI_Mean')
    ax.set_ylabel(target)
    ax.set_title('({}) NDVI -> {}'.format(chr(98 + idx), target), fontweight='bold')
    ax.legend(loc='best', fontsize=6.5, framealpha=0.9)

plt.tight_layout(pad=0.8)
out = r'E:\南宁市街区尺度绿色悖论\data\figures\typology_marginal_effect.png'
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print('\nFigure saved: {}'.format(out))

# ===========================================================
# 4. Summary bar chart of slopes
# ===========================================================
fig2, ax2 = plt.subplots(figsize=(7.08, 3.0))

x_pos = np.arange(len(targets))
width = 0.18
for i, t in enumerate(type_order):
    slopes = []
    errors = []
    sigs = []
    for target in targets:
        row = res_df[(res_df['Typology'] == t) & (res_df['Target'] == target)].iloc[0]
        slopes.append(row['Slope'])
        errors.append(row['SE'] * 1.96)
        sigs.append(row['p'])
    
    bars = ax2.bar(x_pos + i * width, slopes, width, yerr=errors,
                  color=type_colors[t], alpha=0.85, label=t,
                  capsize=2, edgecolor='black', linewidth=0.3)
    
    # Significance stars
    for j, (s, p) in enumerate(zip(slopes, sigs)):
        star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        if star:
            y_offset = s + errors[j] + 0.1 if s > 0 else s - errors[j] - 0.3
            ax2.text(x_pos[j] + i * width, y_offset, star,
                    ha='center', fontsize=7, fontweight='bold', color=type_colors[t])

ax2.set_xticks(x_pos + 1.5 * width)
ax2.set_xticklabels(targets)
ax2.set_ylabel('NDVI Marginal Effect (slope)')
ax2.axhline(y=0, color='black', linewidth=0.5)
ax2.legend(loc='lower left', fontsize=7, framealpha=0.9)
ax2.set_title('NDVI Marginal Effect by Block Typology', fontweight='bold')
ax2.grid(axis='y', alpha=0.3, linewidth=0.5)

plt.tight_layout()
out2 = r'E:\南宁市街区尺度绿色悖论\data\figures\typology_slope_comparison.png'
plt.savefig(out2, dpi=300, bbox_inches='tight')
plt.close()
print('Figure saved: {}'.format(out2))
