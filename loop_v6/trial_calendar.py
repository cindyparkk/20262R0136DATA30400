"""Test distributions of review years inferred from catalog style.
All responses are calendar years, without finer timestamps or reviewer information.
Hold out the query fold AND the candidate's product fold before fitting each tree.
"""
from safe import *
from tree_seven import start
from sklearn.ensemble import ExtraTreesRegressor
import trial_period as linear
import trial_taxjoint as base
from view_dual import digest
import re

KEY='trial_calendar'
SOURCES=base.SOURCES+['https://www.jmlr.org/papers/v7/meinshausen06a.html']
HYPOTHESIS='Can conditional year distributions from catalog formatting improve the category-aware ranker?'
GRID=np.arange(2005,2025)
N=64

def style():
    data=get(BASE/'data/catalog.json')
    def summary(s):
        words=s.split()
        n=len(s)
        sizes=np.asarray([len(w) for w in words] or [0],np.float32)
        tests=(str.isalnum,str.isupper,str.islower,str.isspace,str.isdigit,
               lambda c:ord(c)>127)
        counts=[sum(f(c) for c in s) for f in tests]
        punct=[s.count(c) for c in ('|','-',':','!',',','(','/','\n','&','+','%','"','.',"'")]
        ratio=lambda z:z/max(1,n)
        return [n,len(words),len(set(words)),sizes.max(),sizes.mean(),sizes.std(),
                sum(w.istitle() for w in words),sum(w.isupper() for w in words),
                sum(any(c.isdigit() for c in w) and any(c.isalpha() for c in w) for w in words),
                len(re.findall(r'\b[A-Z]{3,}\b',s)),len(re.findall(r'\s{2,}',s)),
                len(set(s)),len(s)-len(s.rstrip()),*counts,*map(ratio,counts),*punct]
    mat=np.array([sum([summary(row[k]) for k in ('title','features','description','store')],[])
                  for row in data],np.float32)
    assert mat.shape==(50000,156) and np.isfinite(mat).all()
    return mat

def target(y):
    # Ten conditional moments and marginal histograms for minimum, median, maximum, all reviews.
    sort=np.sort(y,axis=1)
    assert sort.shape[1]==5 and np.isfinite(sort).all()
    a=np.stack([sort[:,0],sort[:,2],sort[:,4],sort.mean(1),np.ptp(sort,axis=1)],1)
    a[:,:4]-=2019
    one=np.eye(len(GRID),dtype=np.float64)[(sort.astype(int)-GRID[0]).clip(0,len(GRID)-1)]
    return np.column_stack([a,a*a,one[:,0],one[:,2],one[:,4],one.mean(1)])

def distribution(model,x,y,test):
    sums=np.zeros((len(test),y.shape[1]),np.float64)
    for tree in model.estimators_:
        fit=tree.apply(x)
        leaves=tree.apply(test)
        n=np.bincount(fit,minlength=tree.tree_.node_count)
        assert np.min(n[leaves])>=model.min_samples_leaf
        total=np.zeros((len(n),y.shape[1]),dtype=np.float64)
        np.add.at(total,fit,y)
        sums+=total[leaves]/n[leaves,None]
    p=sums/len(model.estimators_)
    assert np.isfinite(p).all() and (p[:,5:10]>=p[:,:5]**2-1.e-6).all()
    assert np.allclose(p[:,10:].reshape(-1,4,len(GRID)).sum(2),1.)
    return p

def forecast(ctx,t,fit,rows,report=False):
    m,years,part=ctx
    assert len(fit) in (12000,16000) and not np.intersect1d(t['idx'][fit],rows).size
    docs=t['target'][fit]
    assert len(np.unique(docs))==len(docs)
    y=target(years[t['idx'][fit]])
    output=np.full((50000,y.shape[1]),np.nan,np.float32)
    proof=[]
    for b in range(4):
        guard()
        learn=part[docs]!=b
        x=docs[learn]
        test=np.flatnonzero(part==b)
        assert not np.intersect1d(x,test).size and np.isnan(output[test]).all()
        reg=ExtraTreesRegressor(n_estimators=N,min_samples_leaf=12,max_features=.33,
                               max_depth=21,random_state=5201+b,n_jobs=2)
        reg.fit(m[x],y[learn,:5])
        p=distribution(reg,m[x],y[learn],m[test])
        if report:
            assert np.allclose(p[:,:5],reg.predict(m[test]),atol=1.e-6)
            proof.append(dict(fit=digest(x),test=digest(test),n=len(x),out=len(test)))
        output[test]=p
    assert np.isfinite(output).all()
    return output,proof

def blocks(forecast,obs,cand):
    guard()
    y=target(obs).astype('float32')
    res=[]
    for lo in range(0,len(cand),96):
        sl=slice(lo,lo+96)
        z=forecast[cand[sl]]
        v=y[sl,None,:]
        s=np.sqrt(1.+np.maximum(z[:,:,5:10]-z[:,:,:5]**2,0.))
        diff=v[:,:,:5]-z[:,:,:5]
        d=diff/s
        cols=[]
        for j in range(5):
            cols.extend((z[:,:,j],s[:,:,j],diff[:,:,j],np.abs(d[:,:,j])))
        cols.append((-.5*d*d-np.log(s)).sum(2))
        for j in range(4):
            r=slice(10+j*len(GRID),10+(j+1)*len(GRID))
            q=v[:,:,r]
            p=z[:,:,r]
            cdf=np.cumsum(p-q,axis=2)
            cols.extend(((q*np.log(.002+p)).sum(2),np.abs(cdf).sum(2),(cdf*cdf).sum(2)))
        res.append(np.stack(cols,2))
    out=np.concatenate(res)
    assert out.shape==(*cand.shape,33) and np.isfinite(out).all()
    return out

def extra(ctx,t,fit,rows,cand):
    old,info=ctx
    h=base.extra(old,t,fit,rows,cand)
    p,_=forecast(info,t,fit,rows)
    return np.concatenate([h,blocks(p,info[1][rows],cand)],2)

def features(ctx,t,fit,rows,cand):
    x=base.base.features(ctx[0],t,fit,rows,cand)
    assert x.shape[2]==169
    return np.concatenate([x,extra(ctx,t,fit,rows,cand)],2)

def prepare():
    audit=get(EXP/'calendar_check.json')
    assert audit['source']==sha(Path(__file__)) and audit['parent']==sha(ROOT/'trial_taxjoint.py')
    ctx=base.prepare()
    _,years,part=ctx[0][0][1]
    m=style()
    assert digest(m)==audit['style'] and digest(part)==audit['part']
    return ctx,(m,years,part)

def test():
    guard()
    rng=np.random.default_rng(551)
    y=rng.integers(1998,2026,(36,5)).astype('float64')
    m=target(y).astype('float32')
    assert np.array_equal(m,target(y[:,::-1]).astype('float32'))
    cand=np.tile(np.arange(36),(36,1))
    a=blocks(m,y,cand)
    assert np.array_equal(a[:,::-1],blocks(m,y[:,::-1],cand[:,::-1]))
    for j in [2,3,6,7,10,11,14,15,18,19,22,23,25,26,28,29,31,32]:
        assert np.max(np.abs(np.diag(a[:,:,j])))<1.e-5
    print('trial_calendar synthetic permutation and diagonal PASS',flush=True)
    ctx=base.prepare()
    x,years,part=ctx[0][0][1]
    m=style()
    f=np.load(V1/'cache/folds.npy')
    t=meta('train')
    i=np.flatnonzero(f!=0)
    rows=t['idx'][f==0]
    gold=t['target'][f==0]
    pred,proof=forecast((m,years,part),t,i,rows,True)
    a=pred[gold]
    truth=target(years[rows])
    b=linear.features((x,years,part),t,i,rows,gold[:,None])[:,0]
    assert np.allclose(b[:,1],truth[:,3]-b[:,0],atol=1.e-5)
    y=truth[:,3]
    def mae(p):return float(np.abs(p-y).mean())
    errors=[mae(target(years[t['idx'][i]])[:,3].mean()),mae(b[:,0]),mae(a[:,3])]
    z=np.load(V1/'cache/fold0_cand.npy')[:96]
    out=blocks(pred,years[rows[:96]],z)
    assert np.array_equal(out,blocks(pred,years[rows[:96],::-1],z))
    record=dict(n=len(rows),fold=0,proof=proof,mae=errors,source=sha(Path(__file__)),
                style=digest(m),part=digest(part),parent=sha(ROOT/'trial_taxjoint.py'),
                linear=sha(ROOT/'trial_period.py'),width=33,check=digest(out))
    p=EXP/'calendar_check.json'
    if p.exists():assert get(p)==record
    else:save(p,record)
    print('trial_calendar PASS',len(rows),errors,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:start(sys.modules[__name__])
