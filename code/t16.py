"""Sec. S5.5 of the Supplementary Material: predicted octave differences (relative to 1 kHz) between the single-factor deconvolution and the
NLMS algorithm / APA (M=4) for the exponential sweep: ratio |U(k)|^2 (NLMS) and |U(k)|^2 |A(k)|^2 (APA), compared
with the observed differences (rt8.json, rt9.json, rt9_summary.json)."""
import numpy as np, json
from scipy.linalg import solve_toeplitz
import rt4
x = rt4.SW['pink']; N = len(x); fs = 48000
U2 = np.abs(np.fft.fft(x)) ** 2; r = np.real(np.fft.ifft(U2))
a = solve_toeplitz(r[:3], r[1:4]); A2 = np.abs(np.fft.fft(np.r_[1, -a], N)) ** 2; f = np.fft.fftfreq(N, 1 / fs)
OCT = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
om = lambda v: np.array([np.mean(v[(np.abs(f) >= o / np.sqrt(2)) & (np.abs(f) < o * np.sqrt(2))]) for o in OCT])
S = json.load(open('rt9_summary.json')); R8 = json.load(open('rt8.json')); R9 = json.load(open('rt9.json')); out = {}
for sc in ['slow', 'fast']:
    oA = np.array([S[sc][f'd|pink_slide1r8192-pink_M4|oct{o:g}']['mean'] for o in OCT]); oA -= oA[5]
    oN = np.array([np.mean([R9[f'{sc}_{k}']['pink_slide1r8192'][f'oct{o:g}'] - R8[f'{sc}_{k}']['pink_M1'][f'oct{o:g}'] for k in range(2, 10)]) for o in OCT]); oN -= oN[5]
    pA = -10 * np.log10(om(U2 * A2)); pA -= pA[5]; pN = -10 * np.log10(om(U2)); pN -= pN[5]
    out[sc] = dict(octaves=OCT, APA_obs=oA.tolist(), APA_pred=pA.tolist(), NLMS_obs=oN.tolist(), NLMS_pred=pN.tolist())
    print(sc, '\n APA obs', np.round(oA, 1), '\n APA pred', np.round(pA, 1), '\n NLMS obs', np.round(oN, 1), '\n NLMS pred', np.round(pN, 1))
json.dump(out, open('t16.json', 'w'), indent=1)
