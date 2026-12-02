"""robustness study at 48 kHz (same room, same selected parameters as rt8/rt9, test realizations 3-10, H = N/4):
 A 'long': slow fluctuation, runs of P=72 periods (49 s): per-period full-band traces (every N/8), band/octave
           statistics over the last 8 periods (every N/64), acoustic parameters 63 Hz-8 kHz at the end of each of the
           last 8 periods; and the same methods with the parameters selected for the stress test (mismatch).
 B 'mm'  : stress test, P=24, methods with the parameters selected for the slow fluctuation (mismatch, statistics);
           acoustic parameters 63 Hz-8 kHz with the stress-test parameters.
 C 'snr' : slow fluctuation, P=24, SNR 30 and 50 dB, parameters selected at 40 dB (statistics).
 D 'ac'  : slow fluctuation, P=24, SNR 40 dB, acoustic parameters 63 Hz-8 kHz with the selected parameters."""
import numpy as np, json, os, time
from multiprocessing import Pool
from scipy.signal import butter, sosfilt
import rt4, rt7, rt9
from rt4 import N, SW, NA, GSTEP, DELTA, fs
from sweeps import apa_periodic_snap
from slidemodel2 import opt_rho
TEST = list(range(2, 10)); H = N // 4
OCT = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
S8 = json.load(open('rt8.json'))['_selected']; S9 = json.load(open('rt9.json'))['_selected']
METH = ['perfect_M1', 'pink_M1', 'pink_M4', f'perfect_slidex{H}', f'pink_slidex{H}', f'perfect_slide1r{H}', f'pink_slide1r{H}']
SOS = {o: butter(4, [o / np.sqrt(2), min(o * np.sqrt(2), 0.95 * fs / 2)], btype='band', fs=fs, output='sos') for o in OCT}
def params(h, t0):
    out = {}
    for o in OCT:
        y = sosfilt(SOS[o], np.r_[h, np.zeros(4800)])[t0:]
        e = y ** 2; sch = np.cumsum(e[::-1])[::-1]; L = 10 * np.log10(sch / sch[0] + 1e-30); t = np.arange(len(L)) / fs
        def slope(a, b):
            i = (L <= a) & (L >= b); return np.polyfit(t[i], L[i], 1)[0] if i.sum() > 10 else np.nan
        k80 = int(0.08 * fs)
        out[o] = dict(EDT=-60 / slope(0, -10), T20=-60 / slope(-5, -25), C80=10 * np.log10(e[:k80].sum() / e[k80:].sum()))
    return out
def truth(n, Hg):
    tt = n / GSTEP; j = int(tt); ff = tt - j; return ((1 - ff) * Hg[j] + ff * Hg[j + 1])[:N]
def estimates(m, par, ev):
    """snapshots of method m with parameter dict par at sample indices ev."""
    u, d, vref = rt7.G['data'][m.split('_')[0]]; s = m.split('_')[0]
    if '_M' in m:
        M = int(m.split('_M')[1]); mu = par[m]; x = SW[s]; r = np.real(np.fft.ifft(np.abs(np.fft.fft(x)) ** 2))
        Gm = np.array([[r[(a - b) % N] for b in range(M)] for a in range(M)])
        Rinv = np.linalg.inv(Gm + DELTA * np.eye(M)); rr = np.array([r[k % N] for k in range(-M, M + 1)])
        return apa_periodic_snap(u, d, N, M, mu, Rinv, rr, rt7.G['hst'].copy(), NA * N, ev)
    rho = par[m] if 'slide1r' in m else opt_rho(rt9.eps_of(s), par[m], H, rt9.DT[(s, H)], N)[0]
    Hh = np.fft.fft(rt7.G['hst']); W = np.zeros((len(ev), N)); k = 0
    for n in range(NA * N + H - 1, len(u), H):
        while k < len(ev) and ev[k] < n: W[k] = np.real(np.fft.ifft(Hh)); k += 1
        Hh = rho * Hh + (1 - rho) * np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1])
    while k < len(ev): W[k] = np.real(np.fft.ifft(Hh)); k += 1
    return W
def setup(scen, seed, P, snr):
    rt4.P = P; rt4.SNR = snr
    Hg, T, hst, data = rt4.scenario(scen, seed); rt7.G.update(Hg=Hg, data=data, hst=hst); return Hg
def sets(P):
    st = np.array([(P - 8) * N + (k + 1) * (N // 64) - 1 for k in range(8 * 64)])
    pe = np.array([(P - k) * N - 1 for k in range(8, 0, -1)])
    return st, pe
def par_of(sc): p = dict(S8[sc]['param']); p.update(S9[sc]['param']); return p
def job(arg):
    kind, scen, seed, snr = arg; res = {}
    if kind == 'long':
        P = 72; Hg = setup(scen, seed, P, snr); st, pe = sets(P)
        tr = np.array([NA * N + (k + 1) * (N // 8) - 1 for k in range((P - NA) * 8)])
        ev = np.unique(np.r_[tr, st]); itr = np.searchsorted(ev, tr); ist = np.searchsorted(ev, st); ipe = np.searchsorted(ev, pe)
        t0 = int(np.argmax(np.abs(truth(pe[0], Hg)))) - int(0.001 * fs)
        for m in METH:
            W = estimates(m, par_of('slow'), ev)
            per = [np.sum((truth(n, Hg) - W[i]) ** 2) / np.sum(truth(n, Hg) ** 2) for i, n in zip(itr, tr)]
            r = rt7.stats(W[ist], st, Hg); r['per_period'] = np.array(per).reshape(P - NA, 8).mean(1).tolist()
            r['ac'] = [params(W[i], t0) for i in ipe]; res[m] = r; del W
        res['true_ac'] = [params(truth(n, Hg), t0) for n in pe]
        for m in METH:
            if 'slide' in m: continue                      # deconvolution forgetting: mismatch handled below
            res[m + '|mm'] = rt7.stats(estimates(m, par_of('fast'), st), st, Hg)
        for m in METH:
            if 'slide' in m: res[m + '|mm'] = rt7.stats(estimates(m, par_of('fast'), st), st, Hg)
    elif kind == 'mm':
        P = 24; Hg = setup(scen, seed, P, snr); st, pe = sets(P); t0 = int(np.argmax(np.abs(truth(pe[0], Hg)))) - int(0.001 * fs)
        for m in METH:
            res[m + '|mm'] = rt7.stats(estimates(m, par_of('slow'), st), st, Hg)
            res[m] = {'ac': [params(w, t0) for w in estimates(m, par_of('fast'), pe)]}
        res['true_ac'] = [params(truth(n, Hg), t0) for n in pe]
    elif kind == 'snr':
        P = 24; Hg = setup(scen, seed, P, snr); st, pe = sets(P)
        for m in METH: res[m] = rt7.stats(estimates(m, par_of('slow'), st), st, Hg)
    elif kind == 'ac':
        P = 24; Hg = setup(scen, seed, P, snr); st, pe = sets(P); t0 = int(np.argmax(np.abs(truth(pe[0], Hg)))) - int(0.001 * fs)
        for m in METH: res[m] = {'ac': [params(w, t0) for w in estimates(m, par_of('slow'), pe)]}
        res['true_ac'] = [params(truth(n, Hg), t0) for n in pe]
    return f'{kind}_{scen}_{seed}_{snr:g}', res
if __name__ == '__main__':
    t0 = time.time(); OUT = 'rt11.json'; out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [('long', 'slow', k, 40.0) for k in TEST] + [('mm', 'fast', k, 40.0) for k in TEST] + \
           [('snr', 'slow', k, s) for s in (30.0, 50.0) for k in TEST] + [('ac', 'slow', k, 40.0) for k in TEST]
    todo = [a for a in todo if f'{a[0]}_{a[1]}_{a[2]}_{a[3]:g}' not in out]
    with Pool(2) as p:
        for key, res in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w')); print(key, round(time.time() - t0), flush=True)
