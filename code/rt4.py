"""v4 48 kHz study: ISO 9613-1 air absorption, random-walk temperature, stale initialization,
evaluation every N/16 samples, fine step-size grids, 5 realizations, sliding deconvolution
(hops N/4 and N/16) with overlap-aware per-bin optimal forgetting (slidemodel) and estimated noise PSD."""
import numpy as np, json, os, time
from multiprocessing import Pool
from realistic import images, synth, tv_conv, pink_noise, c_of, fs, N, LH
from sweeps import perfect_sweep, pink_sweep, apa_periodic
from slidemodel import rho_table, rho_bins
P = 24; NA = 2; LAST = 8; GSTEP = 2048; ES = N // 16; SNR = 40.0; DELTA = 1e-4 * N
SCEN = {'slow': 0.002, 'fast': 0.02}; SEEDS = [0, 1, 2, 3, 4]; STALE = 0.05
SW = {'perfect': perfect_sweep(N), 'pink': pink_sweep(N, fs, 20.0, 20000.0)}
GRID = {('perfect', 1): [0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.25, 1.5, 1.75],
        ('pink', 1): [0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.25, 1.5, 1.75],
        ('pink', 4): [0.06, 0.09, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.25, 1.5, 1.75]}
def iso_air(f, T=20.0, hr=50.0, pa=101.325):
    """ISO 9613-1 attenuation in dB/m."""
    pr = 101.325; T0 = 293.15; T01 = 273.16; Tk = T + 273.15
    C = -6.8346 * (T01 / Tk) ** 1.261 + 4.6151; h = hr * 10 ** C * pr / pa
    frO = pa / pr * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = pa / pr * (Tk / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((Tk / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 * (pa / pr) ** -1 * (Tk / T0) ** 0.5 + (Tk / T0) ** -2.5 *
           (0.01275 * np.exp(-2239.1 / Tk) / (frO + f ** 2 / frO) + 0.1068 * np.exp(-3352.0 / Tk) / (frN + f ** 2 / frN)))
def air(h, c):
    B = 1024; hop = B // 2; win = np.hanning(B + 1)[:-1]
    f = np.fft.rfftfreq(2 * B, 1 / fs); a = iso_air(f) / 4.343          # energy coefficient 1/m
    out = np.zeros(len(h) + 2 * B)
    for s in range(0, len(h), hop):
        seg = h[s:s + B]; seg = np.pad(seg, (0, B - len(seg))) * win
        t = (s + B / 2) / fs; g = np.exp(-0.5 * a * c * t)
        out[s:s + 2 * B] += np.fft.irfft(np.fft.rfft(seg, 2 * B) * g, 2 * B)
    return out[:len(h)]
def scenario(name, seed):
    rng = np.random.default_rng(1000 + seed + (0 if name == 'slow' else 50))
    dist, amp = images(); L = P * N; ng = L // GSTEP + 2; dt = GSTEP / fs
    T = 20.0 + np.r_[0, np.cumsum(SCEN[name] * np.sqrt(dt) * rng.standard_normal(ng - 1))]
    Hg = np.zeros((ng, LH))
    for j in range(ng):
        c = c_of(T[j]); Hg[j] = air(synth(dist, amp, c, LH, fs, 20), c)
    sc = 1 / np.linalg.norm(Hg[0]); Hg *= sc
    t0 = NA * N / GSTEP; j0 = int(t0); Tst = (1 - (t0 - j0)) * T[j0] + (t0 - j0) * T[j0 + 1] - STALE
    hst = air(synth(dist, amp, c_of(Tst), LH, fs, 20), c_of(Tst))[:N] * sc     # stale initial response
    data = {}
    for s, x in SW.items():
        u = np.tile(x, P); y = tv_conv(u, Hg, GSTEP)
        v = pink_noise(L, np.random.default_rng(2000 + seed)); k = np.sqrt(np.var(y[2 * N:]) * 10 ** (-SNR / 10)); v *= k
        vref = pink_noise(8 * N, np.random.default_rng(3000 + seed)) * k
        data[s] = (u, y + v, vref)
    return Hg, T, hst, data
G = {}
def adaptive(job):
    s, M, mu = job; Hg = G['Hg']; u, d, _ = G['data'][s]; x = SW[s]
    r = np.real(np.fft.ifft(np.abs(np.fft.fft(x)) ** 2))
    Gm = np.array([[r[(a - b) % N] for b in range(M)] for a in range(M)])
    Rinv = np.linalg.inv(Gm + DELTA * np.eye(M)); rr = np.array([r[k % N] for k in range(-M, M + 1)])
    w, mis = apa_periodic(u, d, N, M, mu, Rinv, rr, G['hst'].copy(), NA * N, Hg, GSTEP, ES, 0.0)
    return (s, M, mu, mis.tolist())
def sliding(s, hop, ggrid, tab):
    Hg = G['Hg']; u, d, vref = G['data'][s]; x = SW[s]
    Sv = np.mean([np.abs(np.fft.fft(vref[p * N:(p + 1) * N])) ** 2 for p in range(8)], axis=0)
    eps = Sv / np.abs(np.fft.fft(x)) ** 2                      # per-bin noise variance (estimated)
    n0 = NA * N; evals = [n0 + (k + 1) * ES - 1 for k in range((len(u) - n0) // ES)]
    refs = []
    for n in evals:
        tt = n / GSTEP; jj = int(tt); ff = tt - jj; refs.append(((1 - ff) * Hg[jj] + ff * Hg[jj + 1])[:N])
    ups = list(range(n0 + hop - 1, len(u), hop))
    Ys = [np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1]) for n in ups]
    res = {}
    for gs in ggrid:
        rho = rho_bins(eps, gs, tab); Hh = np.fft.fft(G['hst']); mis = []; ui = 0
        for n, ref in zip(evals, refs):
            while ui < len(ups) and ups[ui] <= n:
                Hh = rho * Hh + (1 - rho) * Ys[ui]; ui += 1
            hh = np.real(np.fft.ifft(Hh)); mis.append(float(np.sum((ref - hh) ** 2) / np.sum(ref ** 2)))
        res[float(gs)] = mis
    return res
def jobs_for(name, seed, out):
    if seed == SEEDS[0]: return [(s, M, mu) for (s, M), g in GRID.items() for mu in g]
    base = out[f'{name}_{SEEDS[0]}']['adaptive']; J = []
    for (s, M), g in GRID.items():
        runs = [a for a in base if a[0] == s and a[1] == M]
        best = min(runs, key=lambda a: np.mean(a[3][-LAST * 16:]))[2]; i = g.index(best)
        J += [(s, M, mu) for mu in g[max(0, i - 2):i + 3]]
    return J
if __name__ == '__main__':
    t0 = time.time(); out = json.load(open('rt4.json')) if os.path.exists('rt4.json') else {}
    tabs = {h: rho_table(N, h) for h in [N // 4, N // 16]}
    ggrid = list(np.geomspace(1e-10, 1e-2, 25))
    for name in SCEN:
        for seed in SEEDS:
            key = f'{name}_{seed}'
            if key in out: continue
            Hg, T, hst, data = scenario(name, seed); G.update(Hg=Hg, data=data, hst=hst)
            print(key, 'scenario', round(time.time() - t0), 'dT', round(T.max() - T.min(), 4), flush=True)
            with Pool(2) as p: A = p.map(adaptive, jobs_for(name, seed, out))
            S = {f'{s}_{h}': sliding(s, h, ggrid, tabs[h]) for s in SW for h in [N // 4, N // 16]}
            out[key] = dict(adaptive=A, sliding=S, T=T.tolist())
            json.dump(out, open('rt4.json', 'w'))
            print(key, 'done', round(time.time() - t0), flush=True)
