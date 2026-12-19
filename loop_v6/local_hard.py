"""Restrict the negative pool to training products excluded together by the OOF scoring model."""
from safe import *
from nested import digest
from reverse_groups import verified,panel
from hard_groups import extract
from span_groups import groups
from stack_folds import parts,read
from oof_diagnostics import standard

PAPER='https://arxiv.org/abs/2007.00808'
MODES=('open','two','three','refit','full')
def refreshed():
    t=meta('train')
    rank=np.empty((16000,200),np.int32)
    folds=np.load(V1/'cache/folds.npy')
    seen=np.zeros(len(rank),np.int32)
    counts=[]
    for tag in '0123':
        guard()
        fit,held,candidates=parts(tag)
        assert np.all(folds[held]==int(tag)) and len(held)==4000
        assert np.all(folds[fit]!=int(tag)) and len(fit)==12000
        a,b=[read(key,tag,fit,held,candidates) for key in ('strict','window_fold')]
        combined=standard(a)+standard(b)
        assert np.isfinite(combined).all()
        order=np.argsort(-combined,axis=1,kind='stable')
        rank[held]=np.take_along_axis(candidates,order,1)
        counts.append(r10(rank[held],t['target'][held]))
        seen[held]+=1
    check(rank)
    assert np.all(seen==1)
    return rank,counts

def mine(source,gold,cat,fold,base,ref,only_leaf,n):
    idx=np.full(50000,-1,np.int32)
    idx[gold]=np.arange(len(gold))
    other=idx[source]
    eligible=(other>=0)&(source!=gold[:,None])&(fold[other]==fold[:,None])
    if only_leaf:eligible&=cat[other]==cat[:,None]
    picked=eligible.sum(1).clip(0,n)
    z=ref.copy()
    for i in range(len(z)):
        selected=list(source[i,eligible[i]][:n])
        if not selected:selected.append(base[i,1])
        for value in ref[i,1:]:
            if len(selected)==3:break
            if value not in selected:selected.append(value)
        z[i,1:]=selected
    check(z)
    assert np.array_equal(z[:,0],gold)
    for j in range(n):
        used=picked>j
        k=idx[z[used,1+j]]
        assert (k>=0).all() and np.all(fold[k]==fold[used])
        if only_leaf:assert np.all(cat[k]==cat[used])
        assert np.all((source[used]==z[used,1+j,None]).any(1))
    assert np.array_equal(z[picked==0],base[picked==0])
    return z,picked

def generate():
    guard()
    t=meta('train')
    cat=t['category'];gold=t['target']
    folds=np.load(V1/'cache/folds.npy')
    order,base,stamp=verified()
    ref=groups(4)
    prior=extract()
    assert digest(prior)==stamp['sampling']['rank']
    fresh,counts=refreshed()
    assert np.array_equal(np.sort(prior,1),np.sort(fresh,1))
    idx=np.full(50000,-1,np.int32)
    idx[gold]=np.arange(len(gold))
    plans={};configs={}
    for name,n in [('closest',1),('open',1),('two',2),('three',3),('refit',1),('full',3)]:
        source=fresh if name in ('refit','full') else prior
        z,used=mine(source,gold,cat,folds,base,ref,name!='open',n)
        plans[name]=z
        picked=idx[z[:,1:]]
        top10=lambda v: (z[:,1:,None]==v[:,None,:10]).sum((0,2)).tolist()
        configs[name]=dict(group=digest(z),counts=np.bincount(used,minlength=4).tolist(),
           changes=int((z!=plans['closest']).any(1).sum()),first=int((z[:,1]!=plans['closest'][:,1]).sum()),
           same_leaf=int((cat[picked[:,0]]==cat).sum()),old10=top10(prior),new10=top10(fresh),
           exposure=int(np.bincount(z[:,1:].flatten()).max()),unique=len(np.unique(z[:,1:])))
    assert configs['closest']['group']==get(EXP/'distractor_pairs.json')['configs']['closest']['group']
    assert np.array_equal(plans['closest'][:,:2],plans['two'][:,:2])
    assert np.array_equal(plans['two'][:,:3],plans['three'][:,:3])
    assert np.array_equal(plans['refit'][:,:2],plans['full'][:,:2])
    assert configs['three']['counts']==configs['full']['counts']
    rec=dict(n=len(gold),order=digest(order),paper=PAPER,code=sha(Path(__file__)),rank=digest(fresh),
        old=digest(prior),hits=counts,parents={k+f:sha(EXP/(k+f+'.json')) for k in ('strict_','window_fold_') for f in '0123'},
        configs=configs)
    return plans,order,rec

def build(mode):
    assert mode in MODES
    plans,order,proof=generate()
    assert proof==get(EXP/'local_hard.json')
    x,spec=panel(plans[mode])
    assert spec['4']['group']==proof['configs'][mode]['group']
    return order,x
if __name__=='__main__':
    plans,order,proof=generate()
    path=EXP/'local_hard.json'
    if path.exists():assert proof==get(path)
    else:save(path,proof)
    print('local_hard PASS',proof['hits'])
    for k,c in proof['configs'].items():print('local_hard',k,c['counts'],c['changes'],c['same_leaf'],sum(c['old10']),sum(c['new10']))
