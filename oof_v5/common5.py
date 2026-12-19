from dataio import *
from evaluate import paired,fused_order
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
OUT=ROOT/'exports'
JOBS=ROOT/'runs'
V4=ROOT.parent/'select_v4'
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def loadstage(part):return np.load(V4/'cache'/f'{part}_stage.npz')
def sample(candidates,mode):
    y=split('train')['target']
    rng=np.random.default_rng(413)
    groups=np.zeros((len(y),4),np.int32)
    for j,(gold,row) in enumerate(zip(y,candidates)):
        wrong=row[row!=gold]
        if mode=='mixed':
            groups[j]=[gold,rng.choice(wrong[:5]),rng.choice(wrong[5:18]),rng.choice(wrong[18:49])]
        else:
            groups[j]=[gold,wrong[0],rng.choice(wrong[1:10]),rng.choice(wrong[10:30])]
    return groups
def export_groups(candidates,mode):
    g=sample(candidates,mode)
    check(g,4)
    t=split('train')['target']
    assert np.array_equal(g[:,0],t)
    assert (candidates[:,:50,None]==g[:,None,1:]).any(1).all()
    other=np.load(V4/'cache/negatives.npy')
    old=np.load(C/'groups.npy')[:2,:,1:].transpose(1,0,2).reshape(len(t),-1)
    res={'queries':len(g),'negative_pairs':int(g[:,1:].size),'unique_items':len(np.unique(g[:,1:])),
         'prior_ce_pairs':int((g[:,1:,None]==old[:,None,:]).any(2).sum()),
         'overlap_v4':int((g[:,1:,None]==other[:,None,1:]).any(2).sum()),
         'sha':digest(g),'hits':hits(candidates,t)}
    np.save(CACHE/(mode+'_groups.npy'),g)
    write(OUT/(mode+'_mining.json'),res)
    print(mode,res,flush=True)

def collect():
    from rankers import rrf
    y=split('train')['target']
    assert len(np.unique(np.concatenate([split(p)['target'] for p in ('train','valid','test')])))==20000
    f=np.load(C/'folds.npy')
    assert np.array_equal(np.bincount(f),[4000]*4)
    log=[]
    pred=np.full((16000,200),-1,np.int32)
    for i in range(4):
        name='fold'+str(i)
        held,train=subset(name)
        assert digest(held['target'])==read(E/'folds.json')[i]['held_sha']
        assert not np.intersect1d(held['idx'],train['idx']).size
        assert not np.intersect1d(held['target'],train['target']).size
        a=ranks_for(name)
        checks={}
        for m in M:
            stat=read(RUN/m/(name+'.json'))
            assert (stat['train'],stat['heldout'],stat['fold'],stat['name'])==(12000,4000,i,m)
            assert hits(a[m],held['target'])['10']==stat['hits10']
            checks[m]=dict(epochs=len(stat['loss']),hits10=stat['hits10'],rank_sha=digest(a[m]))
        p,s=rrf(a,False)
        assert np.array_equal(p,np.load(C/(name+'_cand.npy')))
        pred[f==i]=p
        log.append(dict(fold=i,train=12000,held=4000,overlap=0,held_hash=digest(held['target']),models=checks))
        print('fold',i,'passed',flush=True)
    check(pred)
    assert hits(pred,y)==read(E/'sampling.json')['hits']
    assert np.array_equal(sample(np.load(V4/'cache/mined_rank.npy'),'hard'),np.load(V4/'cache/negatives.npy'))
    np.save(CACHE/'oof.npy',pred)
    write(OUT/'fold_audit.json',log)
    export_groups(pred,'oof')
if __name__=='__main__':collect()
