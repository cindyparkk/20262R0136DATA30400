"""Compare retrievers and listwise models on complete validation only. Everything is keyed to the same 200 candidates."""
from safe import *
from evaluate import paired
from scipy.stats import binomtest
import csv
def rank(a):return np.argsort(np.argsort(-a,axis=1,kind='stable'),axis=1)+1
def norm(x):return (x-x.mean(1,keepdims=True))/np.maximum(.02,x.std(1,keepdims=True))
def compare():
    guard()
    y=meta('valid')['target'];z=stage();ids=z['lam'];cand=z['cand']
    base=np.load(D/'valid_lambda.npy')
    assert (np.diff(base,axis=1)<=0).all()
    r=np.take_along_axis(np.argsort(cand,axis=1),np.argsort(np.argsort(ids,axis=1),axis=1),axis=1)+1
    assert np.array_equal(np.take_along_axis(cand,r-1,axis=1),ids)
    assert np.array_equal(r[:,:50],z['pos'])
    assert len(y)==2000 and len(np.unique(y))==2000 and not np.intersect1d(meta('train')['target'],y).size
    assert np.array_equal(cand,np.load(V4/'cache/valid_hybrid.npz')['cand'])
    law=1/(60.+r)
    out={};top={};scores={}
    def add(tag,s,n=200):
        assert tag not in out and np.isfinite(s).all() and s.shape==(2000,n)
        order=np.argsort(-s,axis=1,kind='stable')
        p=np.take_along_axis(ids[:,:n],order,1)
        hit=r10(p,y)
        assert hit==sum(t in row[:10] for t,row in zip(y,p))
        top[tag]=p[:,:10].copy()
        out[tag]=dict(hits=hit,recall=hit/2000,r1=int((p[:,0]==y).sum()),pool=n,sha=hashlib.sha256(top[tag].tobytes()).hexdigest())
        scores[tag]=s
    def rrf(a,b,n):
        return 2*law[:,:n]+4/(60.+rank(a[:,:n]))+4/(60.+rank(b[:,:n]))
    def metric(x,y0):
        p=paired(x,y0,y)
        p['p']=float(binomtest(p['won'],p['won']+p['lost']).pvalue) if p['won']+p['lost'] else 1.
        return p
    ce={}
    for name in ['spread','old']:
        a=D/f'valid_{name}.npy'
        assert sha(a)==get(EXP/f'wide_{name}.json')['sha']
        ce[name]=np.load(a)
        for n in (50,100,200):
            add(name+'_rrf_'+str(n),rrf(base,ce[name],n),n)
        add(name+'_alone',ce[name])
    anchor='spread_rrf_50'
    assert out[anchor]['hits']==1457 and out['old_rrf_50']['hits']==1450
    from measure import score as v5score
    for mode in ['old','spread']:
        assert np.array_equal(top[mode+'_rrf_50'],v5score('valid',mode)['fusion'][:,:10])
    tree={'base':base}
    for tag in ('consensus','base_softmax','softmax','xendcg'):
        path=D/f'valid_{tag}.npy'
        if not (EXP/f'{tag}_fit.json').exists():continue
        stamp=get(EXP/f'{tag}_fit.json')
        assert stamp['sha']==sha(path) and stamp['model_sha']==sha(R/tag/'model.txt')
        tree[tag]=np.load(path)
    # Fixed comparison of unmodified RRF and normalized scores. Do not tune weights on validation labels.
    if len(tree)==5:tree['committee']=np.mean([norm(tree[k]) for k in ['consensus','softmax','xendcg']],0)
    vote=(norm(ce['old'])+norm(ce['spread']))/2
    for name,a in tree.items():
        add(name+'_tree',a)
        add(name+'_same_rrf',rrf(a,ce['spread'],200))
        add(name+'_score',.2*norm(law)+.4*norm(a)+.4*norm(ce['spread']))
        add(name+'_both',.2*norm(law)+.4*norm(a)+.4*vote)
    best=max(out,key=lambda k:out[k]['hits'])
    for k in out:out[k]['vs_previous']=metric(top[k],top[anchor])
    report=dict(part='valid',n=len(y),catalog=50000,target=1800,reference=anchor,best=best,
        best_hits=out[best]['hits'],models=out,capacity={str(n):int((ids[:,:n]==y[:,None]).any(1).sum()) for n in [50,100,200]},
        script=sha(Path(__file__)),ready=len(tree)==6)
    record='epoch_001' if report['ready'] else 'screen'
    save(EXP/(record+'.json'),report)
    with (EXP/(record+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['name','pool','top1_hits','top10_hits','recall10_pct','won','lost','delta_pp','low95','high95'])
        for k,row in out.items():
            d=row['vs_previous'];w.writerow([k,row['pool'],row['r1'],row['hits'],row['hits']/20,d['won'],d['lost'],d['pp'],*d['ci95']])
    if report['ready']:
        persist(D/'epoch_001_top10.npy',top[best])
        persist(D/'epoch_001_scores.npy',scores[best])
    print('capacity',report['capacity'],'best',best,out[best],flush=True)
    print('validation hits',[(k,v['hits']) for k,v in out.items()],flush=True)
if __name__=='__main__':compare()
