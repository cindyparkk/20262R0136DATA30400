"""Independently recount every scored row and check held-out nearest neighbors on CPU."""
from views import *
from dataio import check,hits
from evaluate import paired
import csv
P=ROOT/'exports'
def main():
    t=split('test');y=t['target']
    orig=np.load(F/'runs/nomic/tuned_test.npy')
    assert hits(orig,y)['10']==1081
    scores=read(P/'validation.json')
    rowdata=[];preds={}
    for file in sorted(P.glob('test_*.json')):
        doc=read(file)
        m=doc['model']
        assert doc['min_cos']>.999
        for kind,h in doc['scores'].items():
            key=f'{m}:{kind}'
            pred=np.load(CACHE/f'test_{m}_{kind}_rank.npy')
            check(pred);assert h==hits(pred,y)
            assert h['10']==sum(label in row[:10] for row,label in zip(pred,y))
            x=np.load(CACHE/f'test_{kind}.npz')
            vec=np.load(CACHE/f'test_{m}_{kind}_q.npy')
            base=F/'runs/nomic' if m=='baseline' or m.startswith('all_') else ROOT/'runs'/m
            cat=np.load(base/'best_catalog.npy',mmap_mode='r')
            idx=np.random.default_rng(304).choice(len(pred),48,replace=False)
            z=vec[idx].astype(float)@cat.astype(float).T
            ref=np.argsort(-z,axis=1,kind='stable')[:,:10]
            agreement=int((pred[idx,:10,None]==ref[:,None,:]).any(2).sum())
            assert agreement>=479
            preds[key]=pred
            comp=paired(pred,orig,y)
            rowdata.append([m,kind,round(x['l'].mean(),3),scores.get(m,{}).get(kind,{}).get('10',''),h['1'],h['10'],h['200'],
                comp['won'],comp['lost'],comp['pp'],*comp['ci95'],agreement])
    with (P/'internal.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow('model input mean_tokens valid_hits_10 test_hits_1 test_hits_10 test_hits_200 won lost gain_pp ci_low ci_high fp64_agree_480'.split())
        w.writerows(rowdata)
    pairs={}
    for a,pa in preds.items():
        for b,pb in preds.items():
            if a!=b:pairs[a+' vs '+b]=paired(pa,pb,y)
    write(P/'paired.json',pairs)
    for k in ('short','long'):
        ch=read(P/f'choice_{k}.json')
        tag=ch['model']+':'+ch['input']
        p=preds[tag]
        report=read(P/f'cascade_{k}_test.json')
        assert report['nomic']['new']==hits(p,y)
        assert report['fusion']['old']['10']==1444
        for part in ('valid','test'):
            s=np.load(CACHE/k/f'{part}_stage.npz')
            ce=np.load(CACHE/k/f'{part}_ce.npy')
            fusion=np.load(CACHE/k/f'{part}_fusion.npy')
            assert np.isfinite(ce).all()
            for c,l,z,row in zip(s['cand'],s['lam'],ce,fusion):
                r0={v:j for j,v in enumerate(c,1)}
                r1={v:j for j,v in enumerate(l,1)}
                r2={l[i]:j for j,i in enumerate(sorted(range(50),key=lambda i:-z[i]),1)}
                top=sorted(l[:50],key=lambda x:-(2/(60+r0[x])+4/(60+r1[x])+4/(60+r2[x])))[:10]
                assert top==row[:10].tolist()
            assert read(P/f'cascade_{k}_{part}.json')['fusion']['new']==hits(fusion,split(part)['target'])
        print(k,tag,'encoder',hits(p,y)['10'],'fusion',report['fusion']['new']['10'],flush=True)
    print('PASS',len(rowdata),'profiles',len(rowdata)*2000,'queries',min(row[-1] for row in rowdata),'min FP64 agreement; 8000 fixed pipeline rows',flush=True)
if __name__=='__main__':main()
