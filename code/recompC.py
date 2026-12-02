import json,numpy as np
from common import *; from theory2 import transient
C=json.load(open('expC2.json')); mx=0; mxold=0
for o in C:
    th=transient(SWEEPS[o['s']],N,o['M'],o['mu'],DELTA,SV2,H,40)
    d_old=np.max(np.abs(10*np.log10(np.array(o['mc'])/np.array(o['theory']))))
    d_new=np.max(np.abs(10*np.log10(np.array(o['mc'])/th)))
    print(o['s'],o['M'],round(o['mu'],3),'maxdev old %.3f new %.3f'%(d_old,d_new))
    o['theory']=th.tolist(); mx=max(mx,d_new); mxold=max(mxold,d_old)
json.dump(C,open('expC2.json','w')); print('max',mxold,mx)
