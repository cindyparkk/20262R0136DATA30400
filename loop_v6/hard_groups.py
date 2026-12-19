"""Keep three OOF negatives fixed and sample four more from cross-fitted CEs."""
from safe import *
from span_groups import digest,panel,groups as original,sources
from oof_diagnostics import load,load_block,read_fold,standard

def extract():
    guard()
    gold=meta('train')['target']
    splits=np.load(V1/'cache/folds.npy')
    rank=np.empty((16000,200),np.int32)
    c=np.load(V5/'cache/oof.npy')
    audit=get(EXP/'oof_diagnostics.json')
    assert audit['code']==sha(ROOT/'oof_diagnostics.py')
    assert np.bincount(splits).tolist()==[4000]*4
    for i in range(4):
        guard()
        held=splits==i
        assert not np.intersect1d(gold[held],gold[~held]).size
        ids=c[held]
        check(ids)
        assert audit['folds'][i]['source']==sha(EXP/f'near_fold{i}.json')
        a=load_block(str(i),ids)
        b,_=load(str(i),ids)
        z=read_fold(i,ids)
        s=standard(a)+standard(b)+standard(z)
        assert np.isfinite(s).all()
        rank[held]=np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable'),1)
        expected=audit['folds'][i]['scores']['all']['counts']
        actual=[int((rank[held,:n]==gold[held,None]).sum()) for n in (1,10,50,200)]
        assert expected==actual
    check(rank)
    assert np.array_equal(np.sort(rank,1),np.sort(c,1))
    return rank

def mine(ranked):
    ref=original(8)
    g=ref.copy()
    rng=np.random.default_rng(971207)
    for i,row in enumerate(ranked):
        wrong=row[row!=g[i,0]]
        for j,(a,b) in enumerate(((0,5),(5,10),(10,18),(18,49)),4):
            valid=[k for k in wrong[a:b] if k not in g[i,1:4]]
            g[i,j]=rng.choice(valid)
    check(g)
    assert np.array_equal(g[:,:4],ref[:,:4])
    assert (g[:,4:,None]==ranked[:,None,:50]).any(2).all()
    return g

def groups(n):
    assert n==8
    return mine(extract())

def audit():
    guard()
    prior=get(EXP/'span_groups.json')
    assert prior['code']==sha(ROOT/'span_groups.py') and prior['spans']==sources()
    control=np.load(V5/'cache/lam.npy')
    ref=original(8)
    assert np.array_equal(mine(control),ref)
    assert prior['rank']==digest(control) and prior['groups']['8']['group']==digest(ref)
    ce=extract()
    g=mine(ce)
    def stats(ranked,x):
        # Ranks among incorrect products only.
        eq=ranked[:,:,None]==x[:,None,4:]
        assert (eq.sum(1)==1).all()
        pos=eq.argmax(1)
        hit=ranked==x[:,0,None]
        r=pos+1-(hit.any(1)[:,None]&(hit.argmax(1)[:,None]<pos))
        return dict(top10=int((r<=10).sum()),top50=int((r<=50).sum()),
                    bands=[r.min(0).tolist(),r.max(0).tolist()],median=float(np.median(r)))
    report={key:[stats(bank,x) for x in (ref,g)] for key,bank in [('old',control),('new',ce)]}
    for j,name in enumerate(('old','new')):
        assert report[name][j]['bands']==[[1,6,11,19],[5,10,18,49]]
    retained=int((g[:,4:,None]==ref[:,None,4:]).any(2).sum())
    _,counts=panel(g)
    assert counts['4']==prior['groups']['4']
    result=dict(folds=4,training=16000,overlap=0,groups=counts,retained=retained,stats=report,spans=sources(),
                code=sha(Path(__file__)),control=sha(EXP/'span_groups.json'),rank=digest(ce),
                crossfit=sha(EXP/'oof_diagnostics.json'))
    path=EXP/'hard_groups.json'
    if path.exists():assert get(path)==result
    else:save(path,result)
    print('CE negative audit PASS',retained,report,flush=True)
if __name__=='__main__':audit()
