"""Replace one lexical confuser by a candidate near the positive in cross-fitted ranks."""
from safe import *
from nested import data,digest,hard
from small_ce import negatives,split_data

def ordered(tag):
    folds,pool,t=data()
    assert tag in ('0','1','2','3','valid')
    active=np.ones(len(folds),bool) if tag=='valid' else folds!=int(tag)
    ranked=np.full((len(folds),48),-1,np.int32)
    for group in range(4):
        if str(group)==tag:continue
        code=str(group) if tag=='valid' else ''.join(sorted([tag,str(group)]))
        excluded=np.isin(folds,[int(c) for c in code])
        assert excluded[~active].all()
        targets=t['target'][:,None]
        fit=np.flatnonzero(~excluded&(pool==targets).any(1))
        held=np.flatnonzero(excluded)
        stamp=get(EXP/f'nested_{code}.json')
        assert (stamp['fit'],stamp['held'],stamp['pool'])==(digest(fit),digest(held),digest(pool))
        assert not np.intersect1d(t['target'][fit],t['target'][held]).size
        path=D/f'nested_{code}.npy'
        assert sha(path)==stamp['sha']
        loc=folds[held]==group
        rows=held[loc]
        assert active[rows].all() and (ranked[rows]==-1).all()
        ranked[rows]=np.take_along_axis(pool[rows],np.load(path)[loc],axis=1)
    check(ranked[active])
    assert (ranked[~active]==-1).all()
    return ranked[active]

def choose(lex,ranked,seed):
    check(ranked)
    assert ranked.shape==(lex.shape[1],48) and lex.shape==(3,len(ranked),4)
    for row in lex:check(row)
    assert (lex[:,:,0]==lex[0,None,:,0]).all()
    present=ranked==lex[0,:,0,None]
    # The last two confusers per epoch are kept byte-for-byte. Avoid reusing
    # these six candidates, as well as the positive, in the new first slot.
    ok=~present
    for epoch in lex:
        for col in (2,3):ok&=ranked!=epoch[:,col,None]
    assert ok.sum(1).min()>=41
    rows=np.flatnonzero(present.any(1))
    pos=present.argmax(1)
    gap=np.abs(np.arange(48)[None,:]-pos[:,None])
    rng=np.random.default_rng(seed)
    # Gumbel top-k gives three different draws without replacement.
    utility=rng.gumbel(size=ok.shape)-gap/3.
    utility[~ok]=-np.inf
    choice=np.argsort(-utility,axis=1,kind='stable')[:,:3]
    picks=np.take_along_axis(ranked,choice,axis=1)
    out=lex.copy()
    out[:,rows,1]=picks[rows].T
    check(picks[rows])
    for row in out:check(row)
    assert np.array_equal(out[:,:,2:],lex[:,:,2:])
    assert np.array_equal(out[:,~present.any(1)],lex[:,~present.any(1)])
    dist=np.take_along_axis(gap,choice,axis=1)[rows]
    assert dist.min()>0
    def measured(candidates):
        same=ranked[:,None,:]==candidates.T[:,:,None]
        return [int(same[:,:,:k].any(2).sum()) for k in [6,17,48]]
    stats=dict(covered=len(rows),n=len(out[0]),swaps=int((lex[:,:,1]!=out[:,:,1]).sum()),
               distance=np.quantile(dist,[.25,.5,.75,.95]).tolist(),
               first_before=measured(lex[:,:,1]),first_after=measured(out[:,:,1]))
    return out,stats

def prepare(tag):
    guard()
    idx,truth,rows,ids=split_data(tag)
    assert not np.intersect1d(rows,idx).size
    lex=negatives(idx,truth)
    base=get(EXP/f'crossfit_{tag}.json')
    assert digest(lex)==base['negative_sha']
    nested=hard(tag)
    assert digest(nested)==get(EXP/f'relation_{tag}.json')['negative_sha']
    ordered_ids=ordered(tag)
    assert np.array_equal(nested[:,:,0],lex[:,:,0])
    assert np.all((ordered_ids[:,None,:]==nested[:,:,1].T[:,:,None]).any(2))
    out,stats=choose(lex,ordered_ids,3462)
    stats.update(sha=digest(out),lex=digest(lex),nested=digest(nested),rank=digest(ordered_ids))
    return out,stats

def test():
    guard()
    out=EXP/'near_audit.json'
    assert not out.exists()
    result={}
    for tag in ('valid','0','1','2','3'):
        a,stats=prepare(tag)
        assert len(a[0])==(16000 if tag=='valid' else 12000)
        assert stats['covered']>len(a[0])//2
        result[tag]=stats
        print('near checked',tag,stats['n'],stats['covered'],stats['swaps'],stats['distance'],
              stats['first_before'],stats['first_after'],flush=True)
    save(out,dict(profiles=result,script=sha(Path(__file__)),sources=[sha(ROOT/n) for n in ('small_ce.py','nested.py')]))
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
