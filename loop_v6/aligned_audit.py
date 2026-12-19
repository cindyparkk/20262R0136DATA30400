"""Rebuild the final tree from saved OOF scores without using the training-time swap function."""
from safe import *
import re
KEY='trial_aligned_audit'
def restrict():
    def gate(kind,args):
        if kind!='open' or not isinstance(args[0],(str,bytes,Path)):return
        path=os.fsdecode(args[0])
        name=path.rsplit('/',1)[-1]
        if name.startswith(('train_select_','test_queries.','test.npz','test.json','diagnose_cascade_')) or re.search(r'/cascade_[0-3]([/.]|$)',path):
            raise PermissionError('excluded input for independent reconstruction')
    sys.addaudithook(gate)
    for name in ('train_select_384.npz','cascade_0.npy','cascade_1.json','test_queries.json','test.npz'):
        try:
            with (D/name).open('rb'):raise AssertionError('forbidden path opened')
        except PermissionError:continue
        raise AssertionError('guard did not run')

def main():
    guard()
    assert sys.argv[1:]==['train']
    dest=EXP/'aligned_audit.json'
    assert not dest.exists() and not (R/KEY).exists()
    restrict()
    import trial_taxjoint as base
    import tree_seven
    from nested import digest
    from first_swap import first
    from window_shift import block
    from view_dual import parts
    from types import SimpleNamespace
    ref=get(EXP/'trial_realigned.json')
    assert ref['width']==364 and ref['original']==sha(R/'trial_taxjoint/model.txt')
    path=R/'trial_realigned/model.txt'
    assert sha(path)==ref['model']
    notes=[]
    held_count=np.zeros(16000,np.int32)
    def features(ctx,t,fit,rows,cand):
        tag=str(len(notes))
        tr,h,ids=parts(tag)
        assert np.array_equal(tr,fit) and np.array_equal(t['idx'][h],rows) and np.array_equal(cand,ids)
        assert len(h)==4000 and len(tr)==12000 and not np.intersect1d(t['target'][tr],t['target'][h]).size
        arrays=[]
        for src in ('strict','window_fold'):
            key=src+'_'+tag
            meta_path=EXP/(key+'.json')
            assert sha(meta_path)==ref['oof']['files'][key]
            a=get(meta_path)
            assert a['held']==digest(h) and a['candidates']==digest(ids)
            assert a['fit']==digest(tr if src=='strict' else t['idx'][tr])
            p=D/(key+'.npy')
            assert sha(p)==a['sha']
            z=np.load(p).astype('float32')
            assert z.shape==ids.shape and np.isfinite(z).all()
            arrays.append(z)
        u,v=arrays
        initial=np.load(V1/'cache'/('fold'+tag+'_features.npy'),mmap_mode='r')
        x=base.features(ctx,t,fit,rows,cand)
        assert x.shape==(*cand.shape,198)
        out=np.concatenate([x[:,:,:46],first(initial,u),x[:,:,61:158],block(v,u),x[:,:,169:]],axis=2)
        assert out.shape==x.shape and np.array_equal(out[:,:,46],u) and np.array_equal(out[:,:,158],v)
        valid=(cand==t['target'][h,None]).any(1)
        held_count[h]+=1
        notes.append(dict(tag=tag,fit=digest(tr),held=digest(h),candidates=digest(ids),extra=digest(out),kept=int(valid.sum())))
        return out
    (R/KEY).mkdir(exist_ok=False)
    tree_seven.train(SimpleNamespace(KEY=KEY,prepare=base.prepare,features=features))
    other=R/KEY/'model.txt'
    assert other.read_bytes()==path.read_bytes()
    assert np.all(held_count==1) and sum(x['kept'] for x in notes)==15230
    save(dest,dict(source=sha(Path(__file__)),n=16000,rows=15230,width=364,folds=notes,sha=sha(other),
            trainer=sha(ROOT/'tree_seven.py'),equal=True))
    print(KEY,'DONE',len(notes),sha(other),flush=True)
if __name__=='__main__':main()
