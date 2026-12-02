# in-band (20 Hz - 3.8 kHz) vs full-band tracking MSD in the validation setting (exact model / sliding model)
# mu for the perfect sweep: optimum rho*=0.382 of Eq. (20), mu=1-rho*=0.618 (Sec. 5.3); for the exponential sweep: best step sizes of the exact model (Fig. 4b)
import numpy as np, json
from scipy.linalg import solve_discrete_lyapunov
from common import *; from theory2 import system
from slidemodel import rho_table, rho_bins, J_bin
SQ2=SV2/N**2; f=np.fft.fftfreq(N,1/fs); inb=(np.abs(f)>=20)&(np.abs(f)<=3800)
def perbin(u,M,mu):
    F,Gv,Gq=system(u,N,M,mu,DELTA); Q=SV2*np.outer(Gv,Gv)+SQ2*Gq@Gq.T
    P=solve_discrete_lyapunov(F,Q)[:N,:N]; Fm=np.fft.fft(np.eye(N))
    return np.real(np.einsum('ij,jk,ik->i',Fm,P,Fm.conj()))      # E|C_k|^2 ; sum/N = MSD
out={}; db=lambda v:10*np.log10(v)
Hk=np.abs(np.fft.fft(H))**2
for s,M,mu in [('perfect',1,0.618),('pink',1,1.0),('pink',2,0.3843),('pink',4,0.2031)]:
    pb=perbin(SWEEPS[s],M,mu)
    out[f'{s}_M{M}']=dict(mu=mu,full=float(db(pb.sum()/N)),inband=float(db(pb[inb].sum()/Hk[inb].sum())),full_norm=float(db(pb.sum()/Hk.sum())))
    print(s,M,mu,out[f'{s}_M{M}'],flush=True)
for s in ['perfect','pink']:
    x=SWEEPS[s]; eps=SV2*N/np.abs(np.fft.fft(x))**2; gs=N*SQ2; hop=N//4
    rho=rho_bins(eps,gs,rho_table(N,hop)); Jk=np.array([J_bin(r,e,gs,N,hop) for r,e in zip(rho,eps)])
    out[f'{s}_slide']=dict(full=float(db(Jk.sum()/Hk.sum())),inband=float(db(Jk[inb].sum()/Hk[inb].sum())))
    print(s,'slide',out[f'{s}_slide'])
json.dump(out,open('t13.json','w'),indent=1)
