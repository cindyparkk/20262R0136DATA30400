"""Fit text-only category assignments. Back off small groups to broader models."""
from safe import *
from routing import inputs,source,profile,predict,tree,parts,softmax,digest

MINIMUM=400
def apply_plan(data,t,tag):
    fit,h,ids=parts(tag)
    assert not np.intersect1d(fit,h).size
    rows=t['idx'][h] if tag!='valid' else meta('valid')['idx']
    assert not np.intersect1d(t['idx'][fit],rows).size
    a,b=data
    protos=profile(a[t['idx'][fit]],b[t['target'][fit]],t['category'][fit])
    score=predict(a[rows],*protos)
    v=score-score.mean(axis=1,keepdims=True)
    prob=softmax(v/v.std(axis=1,keepdims=True).clip(.01),axis=1)
    parent,child=paths=tree(fit)
    assert set(parent)==set(range(13)) and set(child)==set(range(38))
    x=prob@np.eye(13)[parent]
    y=prob@np.eye(38)[child]
    p=x.argmax(1)
    edges=np.zeros((38,13))
    edges[child,parent]=1
    assert np.all(edges.sum(1)==1) and np.allclose(y@edges,x,rtol=1e-11,atol=1e-11)
    sub=(y*edges.T[p]).argmax(1)
    assert np.all(edges[sub,p]==1)
    note=dict(training=len(fit),held=len(h),fit=digest(fit),evaluation=digest(h),
              tree=digest(paths),assign=digest(p),mass=digest(x),sub=digest(sub),candidates=digest(ids))
    if tag!='valid':
        prior=get(EXP/'routing.json')['cases'][tag]
        assert all(note[k]==prior[k] for k in ('training','held','fit','evaluation','tree','assign','mass'))
    return h,p,sub,note

def build(valid=False):
    guard()
    prior=get(EXP/'routing.json')
    assert prior['source']==source()
    t=meta('train')
    data=inputs()
    n=18000 if valid else 16000
    p=np.full(n,-1,np.int32)
    sub=p.copy()
    train={};held=None
    for tag in ['0','1','2','3']+(['valid'] if valid else []):
        guard()
        h,a,b,note=apply_plan(data,t,tag)
        assert np.all(p[h]==-1)
        p[h]=a
        sub[h]=b
        if tag!='valid':train[tag]=note
        else:held=note
    assert p.min()>=0 and sub.min()>=0 and digest(p[:16000])==prior['train']
    counts=np.bincount(p[:16000],minlength=13)
    sizes=np.bincount(sub[:16000],minlength=38)
    a=np.where(counts[p]>=MINIMUM,p+1,0)
    b=np.where(sizes[sub]>=MINIMUM,sub+14,a)
    assert not np.any((a==0)&(b!=0))
    # A parent with only one eligible populated child may produce identical rows.
    # Reuse the parent if its training assignment matches the child exactly.
    for g in np.unique(b[b>=14]):
        idx=np.flatnonzero(b[:16000]==g)
        assert len(idx)>=MINIMUM and len(np.unique(a[idx]))==1
        if len(idx)==np.sum(a[:16000]==a[idx[0]]):b[b==g]=a[idx[0]]
    result=np.zeros((n,52),bool)
    result[:,0]=True
    result[np.arange(n),a]=True
    result[np.arange(n),b]=True
    assert np.all(result[:16000].sum(0)[result[:16000].any(0)]>=MINIMUM)
    record=dict(source=sha(Path(__file__)),prior=sha(EXP/'routing.json'),minimum=MINIMUM,
                train=train,coarse=digest(a[:16000]),deep=digest(b[:16000]),members=digest(result[:16000]),
                counts=result[:16000].sum(0).tolist(),subcounts=sizes.tolist(),
                pooled=int((a[:16000]==0).sum()),specific=int((b[:16000]>=14).sum()))
    if valid:
        held.update(coarse=digest(a[16000:]),deep=digest(b[16000:]),
                    pooled=int((a[16000:]==0).sum()),specific=int((b[16000:]>=14).sum()))
    return result[:16000],a,b,record,held

def test():
    m,a,b,rec,_=build()
    dest=EXP/'route_plan.json'
    if dest.exists():assert get(dest)==rec
    else:save(dest,rec)
    print('route_plan DONE',m.any(0).sum(),rec['pooled'],rec['specific'],max(rec['subcounts']),flush=True)
if __name__=='__main__':test()
