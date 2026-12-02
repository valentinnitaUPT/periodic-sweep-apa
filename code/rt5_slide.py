"""Re-evaluate the sliding cyclic deconvolution in the 48 kHz study at every N/64 samples, i.e. also
between its updates (same scenarios as rt4.py)."""
import numpy as np, json, os, time
from multiprocessing import Pool
import rt4
from rt4 import N, SCEN, SEEDS, SW
from slidemodel import rho_table
rt4.ES = N // 64
GG = list(np.geomspace(1e-11, 1e-6, 16))
TABS = {h: rho_table(N, h) for h in [N // 4, N // 16]}
def job(key):
    name, seed = key.split('_'); seed = int(seed)
    Hg, T, hst, data = rt4.scenario(name, seed); rt4.G.update(Hg=Hg, data=data, hst=hst)
    S = {f'{s}_{h}': rt4.sliding(s, h, GG, TABS[h]) for s in SW for h in [N // 4, N // 16]}
    return key, S
if __name__ == '__main__':
    t0 = time.time(); out = json.load(open('rt5_slide.json')) if os.path.exists('rt5_slide.json') else {}
    keys = [f'{n}_{s}' for n in SCEN for s in SEEDS if f'{n}_{s}' not in out]
    with Pool(2) as p:
        for key, S in p.imap_unordered(job, keys):
            out[key] = S; json.dump(out, open('rt5_slide.json', 'w')); print(key, round(time.time() - t0), flush=True)
