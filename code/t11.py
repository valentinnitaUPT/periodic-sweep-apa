import numpy as np
from theory2 import steady
from sweeps import perfect_sweep
def exact_perfect(N,M,mu,sv2,sx2=1.0,delta=0.0):
    E=N*sx2; b=mu*E/(E+delta); s=sv2/E; rho=(1-b)**M
    V0=s*(1-rho)/(1+rho)
    Vi=[(1-b)**(2*i)*V0+(1-(1-b)**i)**2*s for i in range(1,M)]
    return (N-M+1)*V0+sum(Vi), N*V0
for N,M,mu in [(2,2,0.5),(64,8,0.25),(64,4,0.25),(1024,4,0.25),(1024,8,0.25)]:
    x=perfect_sweep(N); x/=np.sqrt(np.mean(x**2))
    sv2=1.0 if N==2 else 1e-3
    J=steady(x,N,M,mu,1e-12,sv2)
    new,old=exact_perfect(N,M,mu,sv2)
    print(N,M,mu,'lyap %.6f new %.6f old(18) %.6f | dB lyap %.3f new %.3f old %.3f'%(J,new,old,10*np.log10(J),10*np.log10(new),10*np.log10(old)))
