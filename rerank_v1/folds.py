"""Assign groups of four training products to folds. No valid/test positives used."""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parent
F=R.parent/'finetune_v1'
def main():
    sets=[dict(np.load(F/'cache'/(k+'.npz'))) for k in ('train','valid','test')]
    assert len(np.unique(np.concatenate([a['target'] for a in sets])))==20000
    tr=sets[0]
    rng=np.random.default_rng(304)
    by_cat=[rng.permutation(np.flatnonzero(tr['category']==c)).reshape(-1,4) for c in rng.permutation(500)]
    idx=np.concatenate(by_cat)
    folds=np.full(16000,-1,np.int32)
    for fold in range(4): folds[idx[fold::4].ravel()]=fold
    assert np.array_equal(np.bincount(folds),np.full(4,4000))
    out=[]
    for f in range(4):
        train=tr['target'][folds!=f]; held=tr['target'][folds==f]
        assert len(train)==12000 and not np.intersect1d(train,held).size
        assert len(np.unique(tr['category'][folds==f]))==500
        out.append(dict(fold=f,training=12000,held=4000,categories=500,intersection=0,
                        held_sha=hashlib.sha256(held.tobytes()).hexdigest()))
    np.save(R/'cache/folds.npy',folds)
    (R/'exports/folds.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS',np.bincount(folds),flush=True)
if __name__=='__main__': main()
