"""Table S2 of the Supplementary Material: mean absolute errors of EDT, T20 (%) and C80 (dB), time-reversed octave filters (rt16.json)."""
import json, numpy as np
R = json.load(open('rt16.json')); OCT = ['63', '125', '250', '500', '1000', '2000', '4000', '8000']
METH = ['perfect_M1', 'perfect_slidex8192', 'perfect_slide1r8192', 'pink_M1', 'pink_M4', 'pink_slidex8192', 'pink_slide1r8192']
out = {}
for sc in ['slow', 'fast']:
    keys = [k for k in R if k.startswith(sc)]; o = {}
    for m in METH:
        for p in ['EDT', 'T20', 'C80']:
            e = []
            for k in keys:
                for tr, es in zip(R[k]['true'], R[k][m]):
                    e.append([(es[b][p] - tr[b][p]) / tr[b][p] * 100 if p != 'C80' else es[b][p] - tr[b][p] for b in OCT])
            e = np.abs(np.array(e, float))
            o[f'{m}|{p}'] = dict(mae=np.nanmean(e, 0).tolist(), jnd=np.nanmean(e <= (5 if p != 'C80' else 1), 0).tolist(), nan=int(np.isnan(e).sum()))
    tv = {p: np.mean([[tr[b][p] for b in OCT] for k in keys for tr in R[k]['true']], 0).tolist() for p in ['EDT', 'T20', 'C80']}
    out[sc] = dict(errors=o, true_mean=tv, n=len(keys))
    print(sc, len(keys), {p: np.round(v, 2).tolist() for p, v in tv.items()})
    for m in METH: print('  %-20s T20 %s | EDT %s | C80 %s' % (m, ' '.join('%5.1f' % v for v in o[f'{m}|T20']['mae']), ' '.join('%4.1f' % v for v in o[f'{m}|EDT']['mae']), ' '.join('%4.2f' % v for v in o[f'{m}|C80']['mae'])))
json.dump(out, open('rt16_summary.json', 'w'), indent=1)
