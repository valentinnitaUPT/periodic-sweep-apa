import numpy as np, json
from multiprocessing import Pool
from common import *; from theory2 import transient; from sweeps import apa_run
P=40; R=16
CFG=[('pink',1,0.5),('pink',2,0.5),('pink',4,0.5),('pink',8,0.5),('perfect',4,0.25),('perfect',1,1-(0.75**4)),('perfect',1,0.25)]
def run(cfg):
    s,M,mu=cfg; x=SWEEPS[s]
    th=transient(x,N,M,mu,DELTA,SV2,H,P)
    y=periodic_out(x,H); u=np.tile(x,P+2); d0=np.tile(y,P+2); acc=np.zeros(P+2)   # v18: one extra period of history
    for r in range(R):
        rng=np.random.default_rng(1000*r+M+int(100*mu))
        d=d0+np.sqrt(SV2)*rng.standard_normal(len(u))
        w,tr=apa_run(u,d,N,M,mu,DELTA,np.zeros(N),H[None,:],N,2*N); acc+=tr   # adaptation after two periods: full periodic history
    return dict(s=s,M=M,mu=mu,theory=th.tolist(),mc=(acc[2:]/R).tolist())
if __name__=='__main__':
    with Pool(2) as p: out=p.map(run,CFG)
    json.dump(out,open('expC2.json','w'))
    for o in out:
        th=np.array(o['theory']); mc=np.array(o['mc'])
        fin=th[-1]; k=np.argmax(10*np.log10(th)<10*np.log10(fin)+1)+1
        print(o['s'],o['M'],round(o['mu'],3),'k1dB',k,'final %.2f'%(10*np.log10(fin)),'maxdev %.3f'%np.max(np.abs(10*np.log10(mc/th))))
