"""48 kHz study, deconvolution only (adaptive results from rt8.json, same scenarios and realizations):
(a) per-bin forgetting from the exact model (slidemodel2), drift parameter gs selected on realizations 1-2 (in-band);
(b) a single forgetting factor for all bins, selected on realizations 1-2 (in-band).
Test realizations 3-10, evaluation every N/64 samples over the last 8 periods (rt7.stats), per-period traces."""
import numpy as np, json, os, time
from multiprocessing import Pool
import rt4, rt7, rt8
from rt4 import N, SW
from slidemodel2 import Dtab, opt_rho
TUNE = [0, 1]; TEST = list(range(2, 10)); HOPS = [N // 4, N // 16]
GG = list(np.geomspace(1e-11, 1e-6, 16)); RG = [0.0] + list(1 - np.geomspace(0.7, 2e-3, 19))
OUT = 'rt9.json'
DT = {(s, h): Dtab(SW[s], h) for s in SW for h in HOPS}
def eps_of(s):
    u, d, vref = rt7.G['data'][s]
    Sv = np.mean([np.abs(np.fft.fft(vref[p * N:(p + 1) * N])) ** 2 for p in range(8)], axis=0)
    return Sv / np.abs(np.fft.fft(SW[s])) ** 2
def run(s, hop, rho, trace):
    u, d, vref = rt7.G['data'][s]; ev = rt8.EV_ALL if trace else rt7.evals()
    Hh = np.fft.fft(rt7.G['hst']); W = np.zeros((len(ev), N)); k = 0
    for n in range(rt4.NA * N + hop - 1, len(u), hop):
        while k < len(ev) and ev[k] < n: W[k] = np.real(np.fft.ifft(Hh)); k += 1
        Hh = rho * Hh + (1 - rho) * np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1])
    while k < len(ev): W[k] = np.real(np.fft.ifft(Hh)); k += 1
    return rt8.finish(W) if trace else rt7.stats(W, ev, rt7.G['Hg'])
def job(arg):
    scen, seed, params = arg
    Hg, T, hst, data = rt4.scenario(scen, seed); rt7.G.update(Hg=Hg, data=data, hst=hst); res = {}
    for s in SW:
        eps = eps_of(s)
        for h in HOPS:
            kb, ks = f'{s}_slidex{h}', f'{s}_slide1r{h}'
            if params is None:
                res[kb] = {repr(float(g)): run(s, h, opt_rho(eps, g, h, DT[(s, h)], N)[0], False) for g in GG}
                res[ks] = {repr(float(r)): run(s, h, r, False) for r in RG}
            else:
                res[kb] = run(s, h, opt_rho(eps, params[kb], h, DT[(s, h)], N)[0], True)
                res[ks] = run(s, h, params[ks], True)
    return f'{scen}_{seed}', res
if __name__ == '__main__':
    t0 = time.time(); out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    with Pool(2) as p:
        todo = [(sc, k, None) for sc in ['slow', 'fast'] for k in TUNE if f'{sc}_{k}' not in out]
        for key, res in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w')); print(key, 'tune', round(time.time() - t0), flush=True)
        sel = {sc: rt8.select(out, sc) for sc in ['slow', 'fast']}
        out['_selected'] = {sc: dict(param=sel[sc][0], edge=sel[sc][1]) for sc in sel}; json.dump(out, open(OUT, 'w'))
        print(out['_selected'], flush=True)
        todo = [(sc, k, sel[sc][0]) for sc in ['slow', 'fast'] for k in TEST if f'{sc}_{k}' not in out]
        for key, res in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w'))
            print(key, 'test', round(time.time() - t0), {m: round(v['inband'], 2) for m, v in res.items()}, flush=True)
