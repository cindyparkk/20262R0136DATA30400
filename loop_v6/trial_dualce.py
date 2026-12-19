"""Evaluate a second, cross-fitted CE on top of 324 common inputs."""
from safe import *
from tree_seven import start
import trial_merged as base
import trial_relation as second

KEY='trial_dualce'
SOURCES=sorted(set(base.SOURCES+second.SOURCES))
HYPOTHESIS='Can the nested, kernel-based CE improve a tree already using original CE and multi-view signals?'
def prepare():
    for m in (base,second):
        assert get(ROOT/'cards'/(m.KEY+'.json'))['code_sha']==sha(Path(m.__file__))
    stamp=get(EXP/'relation_audit.json')
    assert stamp['covered']==16000 and stamp['src']==sha(ROOT/'relation.py')
    info=get(EXP/'relation_replay.json')
    assert info['maxdiff']==0. and info['pairs']==400000
    assert info['source']==sha(ROOT/'relation_replay.py')
    return base.prepare()

def features(ctx,t,fit,rows,ids):
    a=base.features(ctx,t,fit,rows,ids)
    b=second.features(ctx[0][0],t,fit,rows,ids)
    assert (a.shape[2],b.shape[2])==(158,72)
    assert np.array_equal(a[:,:,:61],b[:,:,:61])
    return np.concatenate([a,b[:,:,61:]],2)
if __name__=='__main__':start(sys.modules[__name__])
