import json
S = json.load(open('rt9_summary.json'))
ROWS = [('Perf.', 'NLMS', 'perfect_M1'), ('Perf.', 'Sliding, $H=N/4$', 'perfect_slidex8192'), ('Perf.', 'Sliding, $H=N/16$', 'perfect_slidex2048'),
        ('Perf.', 'Sliding, single $\\rho$, $H=N/4$', 'perfect_slide1r8192'), ('Exp.', 'NLMS', 'pink_M1'), ('Exp.', 'APA, $M=4$', 'pink_M4'),
        ('Exp.', 'Sliding, $H=N/4$', 'pink_slidex8192'), ('Exp.', 'Sliding, $H=N/16$', 'pink_slidex2048'), ('Exp.', 'Sliding, single $\\rho$, $H=N/4$', 'pink_slide1r8192')]
for sw, name, k in ROWS:
    v = [S[sc][f'{k}|{b}'] for sc in ('slow', 'fast') for b in ('full', 'inband')]
    print(f'{sw} & {name} & ' + ' & '.join(f'${x:.1f}$' for x in v) + ' \\\\')
