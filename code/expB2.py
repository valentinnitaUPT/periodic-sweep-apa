import numpy as np, json, time
from multiprocessing import Pool
from common import *; from theory2 import steady; from sweeps import apa_run
from scipy.linalg import solve_toeplitz
MS=[1,2,4,8]; MU_T=[1.0,0.7,0.5,0.35,0.25,0.15,0.1,0.05]; MU_S=[1.0,0.5,0.25,0.1]
def th(a):
    s,M,mu=a; return (s,M,mu,steady(SWEEPS[s],N,M,mu,DELTA,SV2))
def mc(a):
    s,M,mu=a; x=SWEEPS[s]
    if s=='pink' and M==1 and mu<0.5: return (s,M,mu,None)
    rng=np.random.default_rng(100000*(s=='pink')+1000*M+int(round(mu*100)))
    P=400 if (s=='pink' and M==1) else 80; disc=P//4
    u=np.tile(x,P+1); d=np.tile(periodic_out(x,H),P+1)+np.sqrt(SV2)*rng.standard_normal(N*(P+1))
    w,tr=apa_run(u,d,N,M,mu,DELTA,H.copy(),H[None,:],N,N)
    return (s,M,mu,float(np.mean(tr[1+disc:])))
def cf(x,M,zeta=False):
    r=np.real(np.fft.ifft(np.abs(np.fft.fft(x))**2))/N
    z=N/(N-M-1) if zeta else 1.0
    if M==1: return z*SV2/r[0]
    a=solve_toeplitz(r[:M-1],r[1:M]); se=r[0]-a@r[1:M]
    return z*SV2*(1+a@a)/se
if __name__=='__main__':
    t=time.time()
    with Pool(2) as p:
        T=p.map(th,[(s,M,mu) for s in SWEEPS for M in MS for mu in MU_T])
        S=p.map(mc,[(s,M,mu) for s in SWEEPS for M in MS for mu in MU_S])
    json.dump(dict(theory=T,mc=S),open('expB2_partial.json','w'))
    tab={s:{M:dict(exact=steady(SWEEPS[s],N,M,1.0,DELTA,SV2),cf=cf(SWEEPS[s],M),cfz=cf(SWEEPS[s],M,True)) for M in [1,2,3,4,8]} for s in SWEEPS}
    json.dump(dict(theory=T,mc=S,table=tab),open('expB2.json','w'),indent=1)
    db=lambda v:10*np.log10(v)
    for a,b in zip([x for x in T if x[2] in MU_S],S):
        print(a[0],a[1],a[2],'th %.2f mc %s'%(db(a[3]),'-' if b[3] is None else '%.2f'%db(b[3])))
    for s in tab:
        for M in tab[s]: print(s,M,'exact %.3f cf %.3f cfz %.3f'%(db(tab[s][M]['exact']),db(tab[s][M]['cf']),db(tab[s][M]['cfz'])))
    print('time',time.time()-t)
