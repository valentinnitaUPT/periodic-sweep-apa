"""Band-limited (20 Hz-20 kHz) and octave-band misalignment in the 48 kHz study, test realizations 3-5,
parameters as selected on realizations 1-2 with the full-band metric (rt5_summary.json)."""
import numpy as np, json, os, time
from multiprocessing import Pool
import rt4
from rt4 import N, SW, NA, P, GSTEP, DELTA, fs
from sweeps import apa_periodic_snap
from slidemodel import rho_table, rho_bins
SM = json.load(open('rt5_summary.json')); TEST = [2, 3, 4]; LAST = 8
OCT = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
f = np.fft.rfftfreq(N, 1 / fs)
WT = np.full(len(f), 2.0); WT[0] = 1.0; WT[-1] = 1.0   # one-sided spectrum: interior bins count twice
BANDS = {'full': (f >= 0), 'inband': (f >= 20) & (f <= 20000), 'hf': (f > 20000)}
for c in OCT: BANDS[f'oct{c:g}'] = (f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))
def evals():
    start = (P - LAST) * N
    return np.array([start + (k + 1) * (N // 64) - 1 for k in range(LAST * 64)])
def stats(W, ev, Hg):
    err = {b: 0.0 for b in BANDS}; ref = {b: 0.0 for b in BANDS}
    for w, n in zip(W, ev):
        t = n / GSTEP; j = int(t); ff = t - j; h = ((1 - ff) * Hg[j] + ff * Hg[j + 1])[:N]
        E = WT * np.abs(np.fft.rfft(h - w)) ** 2; R = WT * np.abs(np.fft.rfft(h)) ** 2
        for b, msk in BANDS.items(): err[b] += E[msk].sum(); ref[b] += R[msk].sum()
    return {b: float(10 * np.log10(err[b] / ref[b])) for b in BANDS}
G = {}
def adaptive(job):
    s, M, mu = job; x = SW[s]; u, d, _ = G['data'][s]
    r = np.real(np.fft.ifft(np.abs(np.fft.fft(x)) ** 2))
    Gm = np.array([[r[(a - b) % N] for b in range(M)] for a in range(M)])
    Rinv = np.linalg.inv(Gm + DELTA * np.eye(M)); rr = np.array([r[k % N] for k in range(-M, M + 1)])
    ev = evals(); W = apa_periodic_snap(u, d, N, M, mu, Rinv, rr, G['hst'].copy(), NA * N, ev)
    return (f'{s}_M{M}', stats(W, ev, G['Hg']))
def sliding(s, hop, gs, tab):
    u, d, vref = G['data'][s]; x = SW[s]
    Sv = np.mean([np.abs(np.fft.fft(vref[p * N:(p + 1) * N])) ** 2 for p in range(8)], axis=0)
    rho = rho_bins(Sv / np.abs(np.fft.fft(x)) ** 2, gs, tab)
    ev = evals(); Hh = np.fft.fft(G['hst']); W = np.zeros((len(ev), N)); k = 0
    for n in range(NA * N + hop - 1, len(u), hop):
        while k < len(ev) and ev[k] < n: W[k] = np.real(np.fft.ifft(Hh)); k += 1
        Hh = rho * Hh + (1 - rho) * np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1])
    while k < len(ev): W[k] = np.real(np.fft.ifft(Hh)); k += 1
    return stats(W, ev, G['Hg'])
if __name__ == '__main__':
    t0 = time.time(); out = json.load(open('rt7.json')) if os.path.exists('rt7.json') else {}
    tabs = {h: rho_table(N, h) for h in [N // 4, N // 16]}
    for scen in ['slow', 'fast']:
        jobs = [(s, M, SM[scen][f'{s}_M{M}']['param']) for s, M in [('perfect', 1), ('pink', 1), ('pink', 4)]]
        for seed in TEST:
            key = f'{scen}_{seed}'
            if key in out: continue
            Hg, T, hst, data = rt4.scenario(scen, seed); G.update(Hg=Hg, data=data, hst=hst)
            with Pool(2) as p: A = dict(p.map(adaptive, jobs))
            for s in SW:
                for h in [N // 4, N // 16]:
                    A[f'{s}_slide{h}'] = sliding(s, h, SM[scen][f'{s}_slide{h}']['param'], tabs[h])
            out[key] = A; json.dump(out, open('rt7.json', 'w'), indent=1)
            print(key, round(time.time() - t0), {k: round(v['inband'], 2) for k, v in A.items()}, flush=True)
