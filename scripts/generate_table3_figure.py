# -*- coding: utf-8 -*-
"""
Generate Table 3 as a high-quality figure for publication.
Based on time_fe_bh_ndvi_vpi_interaction_results.csv
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9

# Load results
results_path = r"E:\南宁市街区尺度绿色悖论\results\time_fe_bh_ndvi_vpi_interaction_results.csv"
df = pd.read_csv(results_path)

# Pivot to wide format
table_data = []
variables = ['ndvi', 'vpi', 'ndvi_x_vpi', 'bh_mean']
var_labels = ['NDVI', 'VPI', 'NDVI × VPI', 'Building Height']
dvs = ['heat_anom', 'o3_anom', 'cei_hour']
dv_labels = ['Heat Anomaly', 'O₃ Anomaly', 'CEI']

# Build table rows
for var, var_label in zip(variables, var_labels):
    row = [var_label]
    for dv in dvs:
        subset = df[(df['Var'] == var) & (df['DV'] == dv)]
        if len(subset) > 0:
            coef = subset['Coef'].values[0]
            se = subset['SE'].values[0]
            p = subset['p'].values[0]
            
            # Format coefficient with significance stars
            if p < 0.001:
                stars = '***'
            elif p < 0.01:
                stars = '**'
            elif p < 0.05:
                stars = '*'
            else:
                stars = ''
            
            coef_str = '{:.3f}{}'.format(coef, stars)
            se_str = '({:.3f})'.format(se)
            row.append(coef_str)
            row.append(se_str)
        else:
            row.append('')
            row.append('')
    table_data.append(row)

# Add R² and N rows
r2_row = ['R²']
n_row = ['N']
for dv in dvs:
    subset = df[df['DV'] == dv].iloc[0]
    r2_row.append('{:.3f}'.format(subset['R2']))
    r2_row.append('')
    n_row.append('{:,}'.format(int(subset['N'])))
    n_row.append('')

table_data.append(r2_row)
table_data.append(n_row)

# Create figure with table
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('tight')
ax.axis('off')

# Build column headers
col_headers = ['Variable']
for dv_label in dv_labels:
    col_headers.extend([dv_label, ''])

# Create table
table = ax.table(cellText=table_data, colLabels=col_headers, cellLoc='center',
                loc='center', bbox=[0, 0, 1, 1])

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

# Style header
for i in range(len(col_headers)):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style data rows
for i in range(1, len(table_data) + 1):
    for j in range(len(col_headers)):
        if i in [len(table_data) - 1, len(table_data)]:  # R² and N rows
            table[(i, j)].set_facecolor('#E7E6E6')
        else:
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F2F2F2')

# Add title
plt.figtext(0.5, 0.98, 'Table 3. Time-Fixed Effects Panel Regression Results (M4 Specification)',
            ha='center', fontsize=11, fontweight='bold')

# Add notes
notes = ('Notes: ***p < 0.001, **p < 0.01, *p < 0.05. Cluster-robust standard errors at grid level (in parentheses). '
         'Time fixed effects (date and hour) included.\n'
         'Dependent variables: Heat Anomaly (K), O₃ Anomaly (μg/m³), CEI (dimensionless).')
plt.figtext(0.05, 0.02, notes, ha='left', fontsize=8, style='italic', wrap=True)

plt.tight_layout(rect=[0, 0.08, 1, 0.96])
plt.savefig(r'E:\南宁市街区尺度绿色悖论\data\figures\table3_regression_results.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('Saved: table3_regression_results.png')
plt.close()

# Also save as a clean text table for reference
with open(r'E:\南宁市街区尺度绿色悖论\data\figures\table3_regression_results.txt', 'w') as f:
    f.write('Table 3. Time-Fixed Effects Panel Regression Results (M4 Specification)\n')
    f.write('='*100 + '\n\n')
    f.write('{:<20} {:<25} {:<25} {:<25}\n'.format('Variable', 'Heat Anomaly', 'O₃ Anomaly', 'CEI'))
    f.write('-'*100 + '\n')
    for row in table_data[:-2]:
        f.write('{:<20} {:<25} {:<25} {:<25}\n'.format(row[0], 
                                                        row[1] + ' ' + row[2] if len(row) > 2 else '',
                                                        row[3] + ' ' + row[4] if len(row) > 4 else '',
                                                        row[5] + ' ' + row[6] if len(row) > 6 else ''))
    f.write('-'*100 + '\n')
    f.write('{:<20} {:<25} {:<25} {:<25}\n'.format('R²', table_data[-2][1], table_data[-2][3], table_data[-2][5]))
    f.write('{:<20} {:<25} {:<25} {:<25}\n'.format('N', table_data[-1][1], table_data[-1][3], table_data[-1][5]))

print('Saved: table3_regression_results.txt')
