"""Train a 364-column LambdaRank model using only outer-fold predictions."""
from safe import *
from aligned_audit import restrict
from types import SimpleNamespace

KEY='nested_tree'

def sources():
    names=('tree_seven','stack_folds','aligned_audit','nested_tree','nested_adapter','trial_taxjoint',
           'first_swap','window_shift','fit_list')
    return {n:sha(ROOT/(n+'.py')) for n in names}

def run(mode):
    guard()
    assert mode in ('control','train','replay')
    restrict()
    import tree_seven,stack_folds as s
    from nested_adapter import saved
    from nested import digest
    from nested_quartets import verified
    dest=EXP/(KEY+'.json')
    key=KEY+('_repeat' if mode=='replay' else '')
    prior=get(EXP/'aligned_audit.json')
    assert prior['equal'] and prior['sha']==sha(R/'trial_realigned/model.txt')
    assert prior['trainer']==sources()['tree_seven']
    folds=[]
    count=np.zeros(16000,np.int16)
    def features(ctx,t,fit,rows,cand):
        tag=str(len(folds))
        tr,h,ids=s.parts(tag)
        assert len(fit)==12000 and len(rows)==4000
        assert np.array_equal(tr,fit) and np.array_equal(t['idx'][h],rows) and np.array_equal(ids,cand)
        assert not np.intersect1d(t['target'][h],t['target'][fit]).size
        count[h]+=1
        kept=int((cand==t['target'][h,None]).any(1).sum())
        old=s.features('realigned',ctx,t,fit,rows,cand)
        note=dict(tag=tag,fit=digest(tr),held=digest(h),candidates=digest(ids),extra=digest(old),kept=kept)
        assert note==prior['folds'][int(tag)]
        assert old.shape==(4000,200,198)
        if mode=='control':
            folds.append(note)
            return old
        guard()
        z,rec=saved(tag)
        group,_,proof=verified(tag)
        assert rec['split']==proof and proof['fit']==note['fit'] and proof['held']==note['held']
        assert proof['candidates']==note['candidates'] and not np.intersect1d(group,t['target'][h]).size
        w=old[:,:,158].copy()
        initial=np.load(V1/'cache'/('fold'+tag+'_features.npy'),mmap_mode='r')
        if mode=='train':out=s.refresh(old,initial,z,w)
        else:
            out=np.concatenate([old[:,:,:46],s.first(initial,z),old[:,:,61:158],
                               s.block(w,z),old[:,:,169:]],axis=2)
        assert out.shape==old.shape and np.array_equal(out[:,:,46],z) and np.array_equal(out[:,:,158],w)
        note.update(new=digest(out),first=sha(EXP/f'nested_adapter_{tag}.json'),
                    second=sha(EXP/f'window_fold_{tag}.json'))
        assert note['new']!=note['extra']
        folds.append(note)
        return out
    if mode=='control':
        t=meta('train')
        tr,h,ids=s.parts('0')
        features(s.prepare(),t,tr,t['idx'][h],ids)
        print(KEY,'control exact',folds[0]['kept'],flush=True)
        return
    assert dest.exists()==(mode=='replay')
    assert all((EXP/f'nested_adapter_{tag}.json').is_file() for tag in '0123')
    (R/key).mkdir(exist_ok=False)
    tree_seven.train(SimpleNamespace(KEY=key,prepare=s.prepare,features=features))
    guard()
    assert len(folds)==4 and (count==1).all() and sum(f['kept'] for f in folds)==15230
    model=R/key/'model.txt'
    obj=dict(source=sources(),control=sha(EXP/'aligned_audit.json'),model=sha(model),
             training=16000,kept=15230,width=364,folds=folds,params=sha(EXP/'consensus_fit.json'))
    if mode=='train':save(dest,obj)
    else:
        assert get(dest)==obj and model.read_bytes()==(R/KEY/'model.txt').read_bytes()
        save(EXP/(key+'.json'),dict(model=obj['model'],record=sha(dest),equal=True))
    print(key,'DONE',obj['model'],flush=True)

if __name__=='__main__':run(sys.argv[1])
