# -*- coding: utf-8 -*-
"""
Update all existing figures to SCS journal standard font sizes.
Modifies matplotlib rcParams and regenerates figures.
"""
from __future__ import print_function
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# SCS Standard rcParams
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9
matplotlib.rcParams['figure.titlesize'] = 12

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = BASE + '/data/figures'

print('='*70)
print('SCS Journal Standard Font Update')
print('='*70)
print('Font sizes (A4 100% zoom):')
print('  - Panel titles: 11pt')
print('  - Axis labels: 10pt')
print('  - Tick labels: 9pt')
print('  - Legend: 9pt')
print('='*70)

# List of figure scripts to regenerate
scripts = [
    'plot_three_indicators.py',
    'plot_shap_feature_importance.py',
    'ml_shap_analysis.py',
    'typology_marginal_effect.py',
]

print('\nRegenerating figures with updated rcParams...')

for script in scripts:
    script_path = BASE + '/scripts/' + script
    if os.path.exists(script_path):
        print('[Running] ' + script)
        try:
            with open(script_path, 'r') as f:
                code = f.read()
            # Execute with updated rcParams
            exec(compile(code, script_path, 'exec'))
            print('  [OK] ' + script)
        except Exception as e:
            print('  [ERROR] ' + str(e))
    else:
        print('[SKIP] ' + script + ' not found')

print('\n' + '='*70)
print('Font update complete')
print('='*70)
