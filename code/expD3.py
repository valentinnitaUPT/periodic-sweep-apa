import numpy as np, json
from multiprocessing import Pool
from common import *; from theory2 import steady; from sweeps import rw_output
SQ2=SV2/N**2; P=400; DISC=150; ES=N//4
def th(c):
    s,M,mu=c; return (s,M,mu,steady(SWEEPS[s],N,M,mu,DELTA,SV2,SQ2))
def data(s,r):
    x=SWEEPS[s]; u=np.tile(x,P); d,Hb=rw_output(u,H,SQ2,ES,17+r)
    d=d+np.sqrt(SV2)*np.random.default_rng(99+r).standard_normal(len(u)); return u,d,Hb
def sliding(args):
    s,hop=args; x=SWEEPS[s]; ak=SV2*N/np.abs(np.fft.fft(x))**2; res={}
    pre=[]
    for r in range(2):
        u,d,Hb=data(s,r); ends=list(range(N-1+hop, len(u), hop)); Ys=[]
        for n in ends:
            Ys.append(np.fft.fft(d[n-N+1:n+1])/np.fft.fft(u[n-N+1:n+1]))
        pre.append((ends,Ys,Hb))
    for b in np.geomspace(1e-5,1e1,25):
        sk=(np.sqrt(b*b+4*ak*b)-b)/(2*ak); rh=(1-sk)**(hop/N); vals=[]
        for ends,Ys,Hb in pre:
            Hh=np.fft.fft(H); errs=[]; cur=None; i=0
            est_at={}
            for n,Y in zip(ends,Ys):
                Hh=rh*Hh+(1-rh)*Y; est_at[n]=Hh.copy()
            # evaluate at the end of each ES block: latest estimate available at that time
            last=None; keys=sorted(est_at); ki=0
            for k in range(DISC*4, len(Hb)):
                t=(k+1)*ES-1
                while ki<len(keys) and keys[ki]<=t: last=est_at[keys[ki]]; ki+=1
                hh=np.real(np.fft.ifft(last)); errs.append(np.sum((Hb[k]-hh)**2))
            vals.append(np.mean(errs))
        res[float(b)]=float(np.mean(vals))
    return (s,hop,res)
if __name__=='__main__':
    D=json.load(open('expD2.json'))
    extra=[(s,M,mu) for s,M in [('perfect',1),('perfect',4),('pink',1),('pink',2),('pink',4)] for mu in [1.25,1.5]]
    with Pool(2) as p:
        T=p.map(th,extra); S=p.map(sliding,[('perfect',ES),('pink',ES),('perfect',N//16),('pink',N//16)])
    D['theory']+=T; D['sliding']={f'{s}_{hop}':res for s,hop,res in S}
    json.dump(D,open('expD3.json','w'),indent=1)
    db=lambda v:10*np.log10(v)
    for t in T: print(t[0],t[1],t[2],'%.2f'%db(t[3]))
    for k,res in D['sliding'].items():
        b,v=min(res.items(),key=lambda kv:kv[1]); print('sliding',k,'best b %.1e'%b,'%.2f'%db(v))
