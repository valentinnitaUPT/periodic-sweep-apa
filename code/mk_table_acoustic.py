import json
S = json.load(open('rt16_summary.json'))
ROWS = [('Perf.', 'NLMS', 'perfect_M1'), ('Perf.', 'Sliding', 'perfect_slidex8192'), ('Perf.', r'Sliding, single $\rho$', 'perfect_slide1r8192'),
        ('Exp.', 'NLMS', 'pink_M1'), ('Exp.', r'APA, $M=4$', 'pink_M4'), ('Exp.', 'Sliding', 'pink_slidex8192'), ('Exp.', r'Sliding, single $\rho$', 'pink_slide1r8192')]
f = lambda v: ('%.0f' % v) if v >= 100 else ('%.1f' % v)
for sw, name, m in ROWS:
    c = []
    for sc in ['slow', 'fast']:
        e = S[sc]['errors']; t = e[f'{m}|T20']['mae']
        c += [f(t[0]), f(t[1]), f(max(t[2:])), f(max(e[f'{m}|EDT']['mae'])), '%.2f' % max(e[f'{m}|C80']['mae'])]
    print(f'{sw} & {name} & ' + ' & '.join(c) + r' \\')
for sc in ['slow', 'fast']: print(sc, {p: [round(min(v), 2), round(max(v), 2)] for p, v in S[sc]['true_mean'].items()})
