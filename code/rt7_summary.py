import json, numpy as np
R=json.load(open('rt7.json')); T95=4.30; out={}
for sc in ['slow','fast']:
    keys=[f'{sc}_{s}' for s in [2,3,4]]; meths=list(R[keys[0]].keys()); o={}
    for m in meths:
        for b in ['full','inband','hf']: o[f'{m}|{b}']=float(np.mean([R[k][m][b] for k in keys]))
    for band in ['full','inband']:
        for a,b_ in [('perfect_slide8192','perfect_M1'),('perfect_slide2048','perfect_M1'),('pink_slide8192','pink_M4'),('pink_slide2048','pink_M4'),('pink_M4','pink_M1')]:
            d=np.array([R[k][a][band]-R[k][b_][band] for k in keys]); o[f'd|{a}-{b_}|{band}']=(float(d.mean()),float(T95*d.std(ddof=1)/np.sqrt(3)))
    out[sc]=o; print(sc)
    for m in meths: print('  %-18s full %6.2f inband %6.2f hf %6.2f'%(m,o[f'{m}|full'],o[f'{m}|inband'],o[f'{m}|hf']))
    for k,v in o.items():
        if k.startswith('d|'): print('  ',k,'%+.2f +- %.2f  [%.2f, %.2f]'%(v[0],v[1],v[0]-v[1],v[0]+v[1]))
json.dump(out,open('rt7_summary.json','w'),indent=1)
