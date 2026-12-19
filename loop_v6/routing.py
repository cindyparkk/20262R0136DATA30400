"""Route queries to coarse category models using only cross-fitted text predictors."""
from safe import *
from taxonomy_fit import tree
from view_dual import parts
from nested import digest
from trial_category import profile,predict,matrix,normalize
from scipy.special import softmax

PAPER='https://research.google/pubs/multi-task-learning-for-personal-search-ranking-with-query-clustering/'

def source():
    return dict(paper=PAPER,code={n:sha(ROOT/(n+'.py')) for n in ('routing','taxonomy_fit','trial_category','view_dual')},
                hierarchy=sha(EXP/'taxonomy_audit.json'))

def inputs():
    q=matrix('q')
    doc=normalize(matrix('title')+.60*matrix('doc')+.20*matrix('features'))
    return q,doc

def gate(data,t,tag):
    guard()
    fit,h,_=parts(tag)
    paths=tree(fit)
    assert digest(paths)==get(EXP/'taxonomy_audit.json')['cases'][tag]['tree']
    assert paths.shape==(2,500) and set(paths[0])==set(range(13))
    assert not np.intersect1d(fit,h).size
    rows=meta('valid')['idx'] if tag=='valid' else t['idx'][h]
    assert not np.intersect1d(rows,t['idx'][fit]).size
    q,d=data
    a,b=profile(q[t['idx'][fit]],d[t['target'][fit]],t['category'][fit])
    s=predict(q[rows],a,b)
    # Normalize by a query's score dispersion. Aggregate probability mass over leaf paths.
    centered=s-s.mean(axis=1,keepdims=True)
    p=softmax(centered/centered.std(axis=1,keepdims=True).clip(.01),axis=1)
    coarse=p@np.eye(13)[paths[0]]
    assert np.isfinite(coarse).all() and np.allclose(coarse.sum(1),1.) and (coarse>=0).all()
    route=coarse.argmax(1)
    info=dict(training=len(fit),held=len(h),fit=digest(fit),evaluation=digest(h),
              tree=digest(paths),assign=digest(route),mass=digest(coarse),
              counts=np.bincount(route,minlength=13).tolist(),maxprob=float(coarse.max(1).mean()))
    return h,route,coarse,paths,info

def build(valid=False):
    guard()
    t=meta('train')
    ctx=inputs()
    reports={}
    assigned=np.full(16000,-1,np.int32)
    seen=np.zeros(len(assigned),np.int8)
    for tag in '0123':
        h,route,p,paths,a=gate(ctx,t,tag)
        assigned[h]=route
        seen[h]+=1
        # Compare only after prediction. Do not feed these diagnostics back to the gate.
        y=paths[0][t['category'][h]]
        acc=(route==y)
        a.update(hits=int(acc.sum()),support=np.bincount(y,minlength=13).tolist(),
                 correct=np.bincount(y[acc],minlength=13).tolist())
        reports[tag]=a
    counts=np.bincount(assigned,minlength=13)
    assert (seen==1).all() and counts.min()>0
    summary=dict(source=source(),cases=reports,train=digest(assigned),counts=counts.tolist(),
                 hits=sum(a['hits'] for a in reports.values()))
    if valid:
        assert get(EXP/'routing.json')==summary
        _,route,p,_,report=gate(ctx,t,'valid')
        return assigned,route,p,report
    return assigned,summary

def test():
    guard()
    a,report=build()
    dest=EXP/'routing.json'
    if dest.exists():assert get(dest)==report
    else:save(dest,report)
    print('routing DONE',len(a),report['hits'],min(report['counts']),max(report['counts']),flush=True)
if __name__=='__main__':test()
