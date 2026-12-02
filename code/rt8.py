"""All methods evaluated every N/64 samples over the
last 8 periods, one-sided weighted spectrum (rt7.stats). Same scenarios as rt4.py."""
import numpy as np, json, os, time, sys
from multiprocessing import Pool
import rt4, rt7
from rt4 import N, SW, GRID
from slidemodel import rho_table
TUNE = [0, 1]; TEST = list(range(2, 10))
GG = list(np.geomspace(1e-11, 1e-6, 16))
HOPS = [N // 4, N // 16]
OUT = 'rt8.json'

from rt4 import NA, P, DELTA, GSTEP
from sweeps import apa_periodic_snap
from slidemodel import rho_bins
EV_ALL = np.array([NA * N + (k + 1) * (N // 64) - 1 for k in range((P - NA) * 64)])
def finish(W):
    """band statistics over the last 8 periods (as rt7.stats) and full-band misalignment per period."""
    Hg = rt7.G['Hg']; st = rt7.stats(W[-rt7.LAST * 64:], EV_ALL[-rt7.LAST * 64:], Hg); per = []
    for i, n in enumerate(EV_ALL):
        tt = n / GSTEP; j = int(tt); ff = tt - j; h = ((1 - ff) * Hg[j] + ff * Hg[j + 1])[:N]
        per.append(np.sum((h - W[i]) ** 2) / np.sum(h ** 2))
    st['per_period'] = np.array(per).reshape(P - NA, 64).mean(1).tolist(); return st
def adaptive_trace(s, M, mu):
    x = SW[s]; u, d, _ = rt7.G['data'][s]; r = np.real(np.fft.ifft(np.abs(np.fft.fft(x)) ** 2))
    Gm = np.array([[r[(a - b) % N] for b in range(M)] for a in range(M)])
    Rinv = np.linalg.inv(Gm + DELTA * np.eye(M)); rr = np.array([r[k % N] for k in range(-M, M + 1)])
    return finish(apa_periodic_snap(u, d, N, M, mu, Rinv, rr, rt7.G['hst'].copy(), NA * N, EV_ALL))
def sliding_trace(s, hop, gs, tab):
    u, d, vref = rt7.G['data'][s]; x = SW[s]
    Sv = np.mean([np.abs(np.fft.fft(vref[p * N:(p + 1) * N])) ** 2 for p in range(8)], axis=0)
    rho = rho_bins(Sv / np.abs(np.fft.fft(x)) ** 2, gs, tab)
    ev = EV_ALL; Hh = np.fft.fft(rt7.G['hst']); W = np.zeros((len(ev), N)); k = 0
    for n in range(NA * N + hop - 1, len(u), hop):
        while k < len(ev) and ev[k] < n: W[k] = np.real(np.fft.ifft(Hh)); k += 1
        Hh = rho * Hh + (1 - rho) * np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1])
    while k < len(ev): W[k] = np.real(np.fft.ifft(Hh)); k += 1
    return finish(W)
def job(arg):
    scen, seed, params = arg
    Hg, T, hst, data = rt4.scenario(scen, seed); rt7.G.update(Hg=Hg, data=data, hst=hst)
    tabs = {h: rho_table(N, h) for h in HOPS}; res = {}
    if params is None:                                   # tuning: full grids
        for (s, M), g in GRID.items():
            res[f'{s}_M{M}'] = {str(mu): rt7.adaptive((s, M, mu))[1] for mu in g}
        for s in SW:
            for h in HOPS:
                res[f'{s}_slide{h}'] = {repr(float(gs)): rt7.sliding(s, h, gs, tabs[h]) for gs in GG}
    else:                                                # test: selected parameters, with per-period traces
        for (s, M) in GRID:
            res[f'{s}_M{M}'] = adaptive_trace(s, M, params[f'{s}_M{M}'])
        for s in SW:
            for h in HOPS:
                res[f'{s}_slide{h}'] = sliding_trace(s, h, params[f'{s}_slide{h}'], tabs[h])
    return f'{scen}_{seed}', res, float(T.max() - T.min())
def select(out, scen):
    P = {}; edge = {}
    for m in out[f'{scen}_{TUNE[0]}']:
        cands = list(out[f'{scen}_{TUNE[0]}'][m].keys())
        lin = lambda c: np.mean([10 ** (out[f'{scen}_{k}'][m][c]['inband'] / 10) for k in TUNE])
        ok = [c for c in cands if np.isfinite(lin(c))]
        best = min(ok, key=lin); P[m] = float(best); edge[m] = best in (cands[0], cands[-1])
    return P, edge
if __name__ == '__main__':
    t0 = time.time(); out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    with Pool(2) as p:
        todo = [(sc, k, None) for sc in ['slow', 'fast'] for k in TUNE if f'{sc}_{k}' not in out]
        for key, res, dT in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w')); print(key, 'tune', round(time.time() - t0), flush=True)
        sel = {sc: select(out, sc) for sc in ['slow', 'fast']}
        out['_selected'] = {sc: dict(param=sel[sc][0], edge=sel[sc][1]) for sc in sel}; json.dump(out, open(OUT, 'w'))
        print(out['_selected'], flush=True)
        todo = [(sc, k, sel[sc][0]) for sc in ['slow', 'fast'] for k in TEST if f'{sc}_{k}' not in out]
        for key, res, dT in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w'))
            print(key, 'test', round(time.time() - t0), {m: round(v['inband'], 2) for m, v in res.items()}, flush=True)
