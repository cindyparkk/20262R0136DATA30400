"""Measure conditional retrieval information inside each held-out training fold only."""
from safe import *
from complement_plan import plan,restrict,training_only,decode,paired,top,digest
from local_kernel import base,read,saved,threadpool_limits
from prob_compare import cross,logsumexp
import complement_fit
KEY='complement_audit'
def restore(tag):
    guard()
    assert tag in ('0','1','2','3','valid')
    key='complement_'+tag
    fit,h,ids,g,order,proof=plan(tag)
    path=D/(key+'.bin.zst')
    r=get(EXP/(key+'.json'))
    assert r['source']==complement_fit.provenance() and proof==r['split'] and r['tag']==tag
    assert r['sha']==sha(path) and path.stat().st_size==r['bytes']
    x=decode(path.read_bytes(),len(h))
    assert digest(x)==r['tested']['values']
    return fit,h,ids,x,r

def standard(z):
    return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(.001)

def stats(raw,ids,y):
    truth=ids==y[:,None]
    where=np.flatnonzero(truth.any(1))
    flag=top(raw,ids)
    nll=logsumexp(raw[where],axis=1)-raw[truth]
    assert np.isfinite(raw).all() and len(where)==len(nll)
    return dict(n=len(raw),kept=len(nll),nll=float(nll.mean()),hits=r10(flag,y),scores=digest(raw)),flag

def analyze(data,extra,ids,y):
    original=data[:,:,1]
    swapped=data.copy()
    swapped[:,:,1]=extra
    joint=np.concatenate([data,extra[:,:,None]],axis=2)
    # A matched extra column with score assignments scrambled within each query.
    rng=np.random.default_rng(877)
    fake=np.concatenate([data,rng.permuted(extra,axis=1)[:,:,None]],axis=2)
    configs={'base':data,'swap':swapped,'shuffled':fake,'both':joint}
    summary={}
    for name,x in configs.items():
        guard()
        z=standard(x)
        scores,folds=cross(z,ids,y)
        info,rank=stats(scores,ids,y)
        if name=='base':before=rank
        info.update(folds=folds,features=digest(z),vs_base=paired(rank,before,y))
        summary[name]=info
    return summary

def run(tag):
    guard()
    assert tag in ('0','1','2','3')
    training_only()
    restrict()
    fit,h,ids,x,rec=restore(tag)
    tr=meta('train')
    rows=tr['idx'][h]
    y=tr['target'][h]
    assert not np.intersect1d(y,tr['target'][fit]).size
    u=saved(tag)[0]
    v=read('window_fold',tag,fit,h,ids)
    assert r10(top(x,ids),y)==rec['tested']['compressed'] and r10(top(v,ids),y)==rec['tested']['baseline']
    data=base(rows,ids,u,v)
    with threadpool_limits(1,user_api='blas'):
        results=analyze(data,x,ids,y)
    obj=dict(source=sha(Path(__file__)),tag=tag,candidates=digest(ids),features=digest(data),
             inputs={k:sha(EXP/(k+'_'+tag+'.json')) for k in ('complement','nested_adapter','window_fold')},
             results=results)
    dest=EXP/(KEY+'_'+tag+'.json')
    if dest.exists():assert get(dest)==obj
    else:save(dest,obj)
    print(KEY,tag,[(k,v['hits'],round(v['nll'],6)) for k,v in results.items()],flush=True)
def test():
    guard()
    training_only()
    restrict()
    rng=np.random.default_rng(919)
    count=440
    y=np.arange(count)
    ids=np.broadcast_to(np.arange(1000,1200),(count,200)).copy()
    ids[:,0]=y
    x=rng.standard_normal((count,200,4))
    x[:,0,0]+=.2
    extra=rng.standard_normal(ids.shape)
    extra[:,0]+=3
    with threadpool_limits(1,user_api='blas'):
        r=analyze(x,extra,ids,y)
    assert r['both']['nll']<r['base']['nll'] and r['both']['hits']>r['shuffled']['hits']+250
    print(KEY,'synthetic independent signal and conditional fit PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run(sys.argv[1])
