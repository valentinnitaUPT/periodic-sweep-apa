import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'legend.fontsize':6.5,
 'xtick.labelsize':7,'ytick.labelsize':7,'lines.linewidth':1.0,'axes.grid':True,'grid.alpha':0.3,'savefig.bbox':'tight'})
W=3.45; import os; out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','figs')+os.sep; os.makedirs(out,exist_ok=True)
db=lambda v:10*np.log10(np.asarray(v,dtype=float))
cols={1:'k',2:'tab:blue',4:'tab:red',8:'tab:green'}; mk={1:'o',2:'s',4:'^',8:'D'}
# sweeps
fig,ax=plt.subplots(2,2,figsize=(2*W,2.8))
for j,(s,lab) in enumerate([('perfect','Perfect sweep'),('pink','Periodic exponential sweep')]):
    x=SWEEPS[s]; ax[0,j].plot(np.arange(N),x,lw=0.5,color='k'); ax[0,j].set_title(lab,fontsize=8); ax[0,j].set_xlim(0,N); ax[0,j].set_xlabel('Sample')
    X=np.abs(np.fft.rfft(x))**2/N; f=np.fft.rfftfreq(N,1/fs)
    ax[1,j].semilogx(f[1:],db(X[1:]),color='k',lw=0.8); ax[1,j].set_xlabel('Frequency (Hz)'); ax[1,j].set_ylim(-45,15)
ax[0,0].set_ylabel('Amplitude'); ax[1,0].set_ylabel('$|U(k)|^2/N$ (dB)')
fig.tight_layout(); fig.savefig(out+'sweeps.pdf'); plt.close()
# steady
B=json.load(open('expB3.json'))
fig,ax=plt.subplots(1,2,figsize=(2*W,2.2),sharey=True)
for j,s in enumerate(['perfect','pink']):
    for M in [1,2,4,8]:
        T=sorted([(t[2],t[3]) for t in B['theory'] if t[0]==s and t[1]==M])
        ax[j].semilogx([t[0] for t in T],db([t[1] for t in T]),color=cols[M],label=f'$M={M}$, exact')
        S=[(t[2],t[3]) for t in B['mc'] if t[0]==s and t[1]==M and t[3] is not None]
        ax[j].semilogx([t[0] for t in S],db([t[1] for t in S]),mk[M],mfc='none',color=cols[M],ms=4)
        if s=='pink': ax[j].plot([1.0],[db(B['table'][s][str(M)]['cf'])],'*',color=cols[M],ms=7,mfc='none')
    ax[j].set_xlabel(r'Step size $\mu$'); ax[j].set_title('(a) Perfect sweep' if j==0 else '(b) Periodic exponential sweep',fontsize=8)
ax[0].set_ylabel('Steady-state misalignment (dB)'); ax[0].legend(loc='lower right')
ax[1].plot([],[],'ko',mfc='none',ms=4,label='simulation'); ax[1].plot([],[],'k*',mfc='none',ms=7,label=r'closed form, $\mu=1$')
h_,l_=ax[1].get_legend_handles_labels(); ax[1].legend(h_[-2:],l_[-2:],loc='lower right')
fig.tight_layout(); fig.savefig(out+'steady.pdf'); plt.close()
# transient
C=json.load(open('expC2.json'))
fig,ax=plt.subplots(1,2,figsize=(2*W,2.2),sharey=True); k=np.arange(1,41)
for o in C:
    th=db(o['theory']); mc=db(o['mc'])
    if o['s']=='perfect':
        if o['M']==4: lab=r'APA, $M=4$, $\mu=0.25$'; c='tab:red'; ls='-'
        elif abs(o['mu']-0.6836)<1e-3: lab=r'NLMS, $\mu=1-0.75^4$'; c='k'; ls='--'
        else: lab=r'NLMS, $\mu=0.25$'; c='0.5'; ls='-'
        ax[0].plot(k,th,ls,color=c,label=lab); ax[0].plot(k[::3],mc[::3],'o',mfc='none',ms=3,color=c)
    else:
        M=o['M']; lab='NLMS' if M==1 else f'APA, $M={M}$'
        ax[1].plot(k,th,color=cols[M],label=lab+r', $\mu=0.5$'); ax[1].plot(k[::3],mc[::3],mk[M],mfc='none',ms=3,color=cols[M])
for j in range(2): ax[j].set_xlabel('Period index'); ax[j].legend(loc='upper right')
ax[0].set_ylabel('Misalignment (dB)'); ax[0].set_title('(a) Perfect sweep',fontsize=8); ax[1].set_title('(b) Periodic exponential sweep',fontsize=8)
fig.tight_layout(); fig.savefig(out+'transient.pdf'); plt.close()
# tracking
D=json.load(open('expD4.json')); a=D['a']; b=D['b']
fig,ax=plt.subplots(1,2,figsize=(2*W,2.2),sharey=True); mu=np.geomspace(0.03,1.5,200)
for M,c in [(1,'k'),(4,'tab:red')]:
    bet=mu*N/(N+1e-4*N); r=(1-bet)**M      # v18: effective step size beta (delta=1e-4 N)
    ok=np.abs(r)<1
    J=((1-r)**2*a+b)/(1-r**2)-b/2
    ax[0].semilogx(mu[ok],db(J[ok]),color=c,label=('NLMS' if M==1 else f'APA, $M={M}$')+', closed form')
    T=sorted([(t[2],t[3]) for t in D['theory'] if t[0]=='perfect' and t[1]==M]); ax[0].semilogx([t[0] for t in T],db([t[1] for t in T]),'+',color=c,ms=5)
    S=[(t[2],t[3]) for t in D['mc'] if t[0]=='perfect' and t[1]==M]; ax[0].semilogx([t[0] for t in S],db([t[1] for t in S]),'o',mfc='none',color=c,ms=4)
for M in [1,2,4]:
    T=sorted([(t[2],t[3]) for t in D['theory'] if t[0]=='pink' and t[1]==M]); ax[1].semilogx([t[0] for t in T],db([t[1] for t in T]),color=cols[M],label=('NLMS' if M==1 else f'APA, $M={M}$')+', exact')
    S=[(t[2],t[3]) for t in D['mc'] if t[0]=='pink' and t[1]==M]; ax[1].semilogx([t[0] for t in S],db([t[1] for t in S]),mk[M],mfc='none',color=cols[M],ms=4)
for j,s in enumerate(['perfect','pink']):
    T12=json.load(open('t12b.json')); ax[j].axhline(T12[f'{s}_256']['mc_all'],color='tab:purple',ls='--',lw=1,label='sliding cyclic deconv.')
    if s=='perfect': ax[j].axhline(db(a+b/2),color='0.4',ls=':',lw=1,label='deconv. of last period')
    ax[j].set_xlabel(r'Step size $\mu$'); ax[j].legend(loc='upper right',fontsize=6)
ax[0].set_ylabel('Tracking MSD (dB)'); ax[0].set_ylim(-31,-12)
ax[0].set_title('(a) Perfect sweep',fontsize=8); ax[1].set_title('(b) Periodic exponential sweep',fontsize=8)
fig.tight_layout(); fig.savefig(out+'tracking.pdf'); plt.close()
# real (rt8: per-period traces, test realizations 3-10, parameters selected in-band)
R8=json.load(open('rt8.json')); R9=json.load(open('rt9.json'))
for _k in R9:
    if _k in R8: R8[_k].update(R9[_k])
Nr=32768; fsr=48000; TEST8=list(range(2,10))
fig,ax=plt.subplots(1,2,figsize=(2*W,2.4),sharey=True)
sty=[('perfect_M1','k','-','perfect, NLMS'),('perfect_slidex8192','k','--','perfect, sliding deconv.'),
     ('pink_M1','0.6','-','exp., NLMS'),('pink_M4','tab:red','-','exp., APA $M=4$'),('pink_slidex8192','tab:red','--','exp., sliding deconv.')]
for j,scen in enumerate(['slow','fast']):
    for key,c,ls,lab in sty:
        C=np.array([db(np.array(R8[f'{scen}_{k}'][key]['per_period'])) for k in TEST8]); t=(np.arange(C.shape[1])+1)*Nr/fsr
        ax[j].plot(t,C.mean(0),color=c,ls=ls,label=lab); ax[j].fill_between(t,C.min(0),C.max(0),color=c,alpha=0.12,lw=0)
    ax[j].set_xlabel('Time since start of adaptation (s)')
    ax[j].set_title('(a) 0.002 $^\\circ$C/$\\sqrt{\\mathrm{s}}$' if j==0 else '(b) 0.02 $^\\circ$C/$\\sqrt{\\mathrm{s}}$ (stress test)',fontsize=8)
ax[0].set_ylabel('Misalignment (dB)'); ax[0].legend(loc='upper right',fontsize=5.8)
fig.tight_layout(); fig.savefig(out+'real.pdf'); plt.close()
# nonlinear
E=json.load(open('expE3.json')); L=E['levels']
fig,ax=plt.subplots(1,2,figsize=(2*W,2.2),sharey=True)
for j,mode in enumerate(['even','odd']):
    ax[j].plot(L,db(E[mode+'_perfect']),'o-',color='k',mfc='none',ms=4,label='perfect sweep, period $N$')
    ax[j].plot(L,db(E[mode+'_pink']),'s-',color='tab:blue',mfc='none',ms=4,label='exp. sweep, period $N$')
    ax[j].plot(L,db(E[mode+'_pink_windowed']),'s--',color='tab:blue',mfc='none',ms=4,label='exp. sweep, period $N$, windowed')
    ax[j].plot(L,db(E[mode+'_pink4N']),'v-',color='tab:green',mfc='none',ms=4,label='exp. sweep, period $4N$')
    ax[j].plot(L,db(E[mode+'_long_ess']),'^-',color='tab:red',mfc='none',ms=4,label='long ESS, windowed')
    ax[j].axhline(db(E['ess_floor']),color='tab:red',ls=':',lw=0.8)
    ax[j].set_xlabel(r'Distortion level $L_{\mathrm{d}}$ (dB)'); ax[j].set_title('(a) Second order' if j==0 else '(b) Third order (re. gain-corrected linear response)',fontsize=8)
ax[0].set_ylabel('Bias (dB)'); ax[0].legend(loc='upper left',fontsize=5.8)
fig.tight_layout(); fig.savefig(out+'nonlinear.pdf'); plt.close()
print('ok')
# octave bands (rt6)
R6=R8; OCT=[31.5,63,125,250,500,1000,2000,4000,8000,16000]
fig,ax=plt.subplots(1,2,figsize=(2*W,2.3),sharey=True)
sty=[('perfect_M1','k','-','o','perfect, NLMS'),('perfect_slidex8192','k','--','s','perfect, sliding deconv.'),('perfect_slide1r8192','k',':','x','perfect, deconv., single $\\rho$'),
     ('pink_M1','0.6','-','o','exp., NLMS'),('pink_M4','tab:red','-','^','exp., APA $M=4$'),('pink_slidex8192','tab:red','--','s','exp., sliding deconv.'),('pink_slide1r8192','tab:red',':','x','exp., deconv., single $\\rho$')]
for j,scen in enumerate(['slow','fast']):
    keys=[f'{scen}_{s}' for s in range(2,10)]
    for m,c,ls,mk_,lab in sty:
        v=[np.mean([R6[k][m][f'oct{o:g}'] for k in keys]) for o in OCT]
        ax[j].semilogx(OCT,v,color=c,ls=ls,marker=mk_,mfc='none',ms=3.5,label=lab)
    ax[j].set_xticks(OCT); ax[j].set_xticklabels(['31.5','63','125','250','500','1k','2k','4k','8k','16k'],fontsize=6)
    ax[j].set_xlabel('Octave band center frequency (Hz)')
    ax[j].set_title('(a) 0.002 $^\\circ$C/$\\sqrt{\\mathrm{s}}$' if j==0 else '(b) 0.02 $^\\circ$C/$\\sqrt{\\mathrm{s}}$ (stress test)',fontsize=8)
ax[0].set_ylabel('Octave-band misalignment (dB)'); h_,l_=ax[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=4,fontsize=6,frameon=False,bbox_to_anchor=(0.5,-0.10))
fig.tight_layout(); fig.savefig(out+'octave.pdf'); plt.close()
print('octave ok')
