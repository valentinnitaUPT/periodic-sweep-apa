import json, numpy as np
A=json.load(open('rt4.json')); S=json.load(open('rt5_slide.json')); db=lambda v:10*np.log10(v)
TUNE=[0,1]; TEST=[2,3,4]; LAST=8; T95={2:12.71,3:4.30,4:3.18,5:2.78}
def lastavg(m,pe):
    m=np.array(m); n=len(m)//pe; return np.mean(m[:pe*n].reshape(n,pe).mean(1)[-LAST:])
out={}
for scen in ['slow','fast']:
    res={}
    for (s,M) in [('perfect',1),('pink',1),('pink',4)]:
        def val(seed,mu): return lastavg([a[3] for a in A[f'{scen}_{seed}']['adaptive'] if a[0]==s and a[1]==M and a[2]==mu][0],16)
        common=set.intersection(*[set(a[2] for a in A[f'{scen}_{k}']['adaptive'] if a[0]==s and a[1]==M) for k in TUNE+TEST])
        mu=min(common,key=lambda m:np.mean([val(k,m) for k in TUNE]))
        g=sorted(common)
        res[f'{s}_M{M}']=dict(param=mu,edge=bool(mu in (g[0],g[-1])),test_db=[float(db(val(k,mu))) for k in TEST],
                              test_mean=float(db(np.mean([val(k,mu) for k in TEST]))))
    for s in ['perfect','pink']:
        for h in ['8192','2048']:
            key=f'{s}_{h}'; gks=list(S[f'{scen}_0'][key].keys())
            def v(seed,g): return lastavg(S[f'{scen}_{seed}'][key][g],64)
            ok=[g for g in gks if all(np.isfinite(v(k,g)) for k in TUNE+TEST)]
            g=min(ok,key=lambda g:np.mean([v(k,g) for k in TUNE]))
            res[f'{s}_slide{h}']=dict(param=float(g),edge=bool(gks.index(g) in (0,len(gks)-1)),test_db=[float(db(v(k,g))) for k in TEST],
                                      test_mean=float(db(np.mean([v(k,g) for k in TEST]))))
    def paired(a,b):
        d=np.array(res[a]['test_db'])-np.array(res[b]['test_db']); return dict(mean=float(d.mean()),ci=float(T95[len(d)]*d.std(ddof=1)/np.sqrt(len(d))),each=d.tolist())
    res['diff']={'slide4-nlms(perf)':paired('perfect_slide8192','perfect_M1'),'slide16-nlms(perf)':paired('perfect_slide2048','perfect_M1'),
                 'slide4-apa4(exp)':paired('pink_slide8192','pink_M4'),'slide16-apa4(exp)':paired('pink_slide2048','pink_M4'),
                 'apa4-nlms(exp)':paired('pink_M4','pink_M1')}
    out[scen]=res
    print(scen)
    for k,vv in res.items():
        if k=='diff':
            for kk,x in vv.items(): print('   %-20s %+.2f +- %.2f'%(kk,x['mean'],x['ci']))
        else: print('   %-18s param %-9.3g edge %s test %6.2f %s'%(k,vv['param'],vv['edge'],vv['test_mean'],np.round(vv['test_db'],2)))
json.dump(out,open('rt5_summary.json','w'),indent=1)
