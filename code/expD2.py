import numpy as np, json
from multiprocessing import Pool
from common import *; from theory2 import steady; from sweeps import apa_run, rw_output
SQ2=SV2/N**2; P=400; DISC=150; ES=N//4
MU_T=np.round(np.geomspace(0.03,1.0,12),4).tolist()
CFG_T=[(s,M,mu) for s,M in [('perfect',1),('perfect',4),('pink',1),('pink',2),('pink',4)] for mu in MU_T]
CFG_S=[(s,M,mu) for s,M in [('perfect',1),('perfect',4),('pink',1),('pink',2),('pink',4)] for mu in [1.0,0.5,0.2,0.08]]
def th(c):
    s,M,mu=c; return (s,M,mu,steady(SWEEPS[s],N,M,mu,DELTA,SV2,SQ2))
def data(s,r):
    x=SWEEPS[s]; u=np.tile(x,P); d,Hb=rw_output(u,H,SQ2,ES,17+r)
    d=d+np.sqrt(SV2)*np.random.default_rng(99+r).standard_normal(len(u)); return u,d,Hb
def mc(c):
    s,M,mu=c; vals=[]
    for r in range(2):
        u,d,Hb=data(s,r)
        w,tr=apa_run(u,d,N,M,mu,DELTA,H.copy(),Hb,ES,N)
        vals.append(np.mean((tr*np.sum(Hb**2,1))[DISC*4:]))
    return (s,M,mu,float(np.mean(vals)))
def block(s):
    """per-period cyclic deconvolution + per-bin exponential smoothing, estimate held one period;
    per-bin forgetting from the scalar local-level optimum with drift parameter b (grid)."""
    x=SWEEPS[s]; U=np.fft.fft(x); ak=SV2*N/np.abs(U)**2
    res={}
    for b in np.geomspace(1e-5,1e-1,17):
        sk=(np.sqrt(b*b+4*ak*b)-b)/(2*ak); rho=1-sk; vals=[]
        for r in range(2):
            u,d,Hb=data(s,r); Hh=np.fft.fft(H); errs=[]
            for p in range(1,P-1):
                Y=np.fft.fft(d[p*N:(p+1)*N])/U; Hh=rho*Hh+(1-rho)*Y; hh=np.real(np.fft.ifft(Hh))
                for q in range(4):
                    errs.append(np.sum((Hb[(p+1)*4+q]-hh)**2))
            vals.append(np.mean(errs[DISC*4:]))
        res[float(b)]=float(np.mean(vals))
    return res
if __name__=='__main__':
    with Pool(2) as p:
        T=p.map(th,CFG_T); S=p.map(mc,CFG_S); B=p.map(block,['perfect','pink'])
    a=SV2; b=N**2*SQ2; s_=(np.sqrt(b*b+4*a*b)-b)/(2*a)
    out=dict(theory=T,mc=S,block=dict(perfect=B[0],pink=B[1]),a=a,b=b,rstar=1-s_,
             Jstar=float((s_**2*a+b)/(s_*(2-s_))-b/2),J_perperiod=a+b/2)
    json.dump(out,open('expD2.json','w'),indent=1)
    db=lambda v:10*np.log10(v)
    print('r*',out['rstar'],'J*',db(out['Jstar']),'per-period',db(out['J_perperiod']))
    for x in S:
        t=[q for q in T if q[0]==x[0] and q[1]==x[1]]
        print(x[0],x[1],x[2],'mc %.2f'%db(x[3]),'exact %.2f'%db(steady(SWEEPS[x[0]],N,x[1],x[2],DELTA,SV2,SQ2)))
    for s in ['perfect','pink']:
        T_=[q for q in T if q[0]==s]; best=min(T_,key=lambda q:q[3]); print(s,'best adaptive',best[1],best[2],'%.2f'%db(best[3]))
        bb=min(out['block'][s].items(),key=lambda kv:kv[1]); print(s,'best block b',bb[0],'%.2f'%db(bb[1]))
