"""same as rt15.py, but at the ends of the LAST eight periods of the 24-period run (period ends 17..24, samples
(P-k)N-1, k=7..0), the interval of Table 2 (Table 3 up to v29); rt15.py used rt11.sets(), whose period ends are one period earlier (16..23).
Output rt16.json. Original rt15 docstring follows.
v22: acoustic parameters (EDT, T20, C80; 63 Hz-8 kHz). Octave bands: third-order Butterworth band-pass (6 poles,
-3 dB at the band edges).
- EDT, T20: filter applied once to the TIME-REVERSED response (ringing before each arrival, ISO 3382-1 practice);
  the time reversal advances the band energy by the filter group delay (about 16 ms at 63 Hz), so the start of the
  decay is taken, as in ISO 3382-1 (Annex A), where the band energy of the TRUE response first rises to 20 dB below
  its maximum; the same start is used for the estimates at that instant. Schroeder curve normalized at that start
  (0 dB) and fitted from it (EDT: 0 to -10 dB; T20: -5 to -25 dB).
- C80: zero-phase filtering with the single-pass magnitude |G(f)| (FFT domain), which does not move energy in time;
  limit 80 ms after the direct sound (broadband arrival of the true response); the symmetric ringing before the
  direct sound is counted as early energy.
Supersedes rt14 (C80 biased by the group-delay advance of the time-reversed filter) and rt12/rt13.
Same methods, estimates and realizations as rt12-rt14."""
import numpy as np, json, os, time
from multiprocessing import Pool
from scipy.signal import butter, sosfilt, sosfreqz
import rt11
from rt11 import METH, TEST, truth, estimates, setup, sets, par_of, N, fs
OCT = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
PRE = 9600; LP = PRE + N + PRE
SOS = {o: butter(3, [o / np.sqrt(2), min(o * np.sqrt(2), 0.95 * fs / 2)], btype='band', fs=fs, output='sos') for o in OCT}
MAG = {o: np.abs(sosfreqz(SOS[o], worN=np.fft.rfftfreq(LP, 1 / fs), fs=fs)[1]) for o in OCT}
pad = lambda h: np.r_[np.zeros(PRE), h, np.zeros(PRE)]
def onsets(h):
    """per band: first index where the time-reversed band energy rises to -20 dB of its maximum"""
    out = {}
    for o in OCT:
        e = sosfilt(SOS[o], pad(h)[::-1])[::-1] ** 2; out[o] = int(np.argmax(e >= 0.01 * e.max()))
    return out
def params(h, nd, on):
    out = {}; td = PRE + nd; k80 = int(0.08 * fs); hp = pad(h); F = np.fft.rfft(hp)
    for o in OCT:
        e = sosfilt(SOS[o], hp[::-1])[::-1] ** 2; t0 = on[o]
        sch = np.cumsum(e[::-1])[::-1]; L = 10 * np.log10(sch / sch[t0] + 1e-30); t = (np.arange(len(L)) - t0) / fs
        def slope(a, b):
            i = (L <= a) & (L >= b) & (t >= 0); return np.polyfit(t[i], L[i], 1)[0] if i.sum() > 10 else np.nan
        ez = np.fft.irfft(F * MAG[o], LP) ** 2
        out[o] = dict(EDT=-60 / slope(0, -10), T20=-60 / slope(-5, -25), C80=10 * np.log10(ez[:td + k80].sum() / ez[td + k80:].sum()))
    return out
def job(arg):
    scen, seed = arg; P = 24; Hg = setup(scen, seed, P, 40.0); st, _ = sets(P)
    pe = np.array([(P - k) * N - 1 for k in range(7, -1, -1)]); assert pe[-1] == st[-1]  # last sample of the run, as in Table 2
    nd = int(np.argmax(np.abs(truth(pe[0], Hg)))); ON = [onsets(truth(n, Hg)) for n in pe]; res = {}
    for m in METH: res[m] = [params(w, nd, ON[i]) for i, w in enumerate(estimates(m, par_of(scen), pe))]
    res['true'] = [params(truth(n, Hg), nd, ON[i]) for i, n in enumerate(pe)]
    return f'{scen}_{seed}', res
if __name__ == '__main__':
    t0 = time.time(); OUT = 'rt16.json'; out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [(sc, k) for sc in ['slow', 'fast'] for k in TEST if f'{sc}_{k}' not in out]
    with Pool(int(os.environ.get('NPROC', 2))) as p:
        for key, res in p.imap_unordered(job, todo):
            out[key] = res; json.dump(out, open(OUT, 'w')); print(key, round(time.time() - t0), flush=True)
