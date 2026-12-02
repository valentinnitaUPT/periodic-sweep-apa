"""(Table S1 of the Supplementary Material from v30): exact model at delta=0 (and at delta=1e-4 N) vs closed form (24)."""
import numpy as np, json
from common import *; from theory2 import steady
from expB2 import cf
db=lambda v:10*np.log10(v); out={}
for M in [1,2,3,4,8]:
    e0=steady(SWEEPS['pink'],N,M,1.0,0.0,SV2); ed=steady(SWEEPS['pink'],N,M,1.0,DELTA,SV2); c=cf(SWEEPS['pink'],M)
    out[M]=dict(exact_delta0=db(e0),exact_delta=db(ed),cf=db(c),diff0=db(e0)-db(c))
    print(M,out[M],flush=True)
json.dump(out,open('t15.json','w'),indent=1)
