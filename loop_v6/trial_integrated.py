"""Cross-fit a single model over both pairwise CE and peer/lexical evidence."""
from safe import *
from tree_seven import start
import trial_ce_oof as cross
import trial_cohort as context
KEY='trial_integrated'
SOURCES=sorted(set(cross.SOURCES+context.SOURCES))
HYPOTHESIS='Can a compact cross-encoder improve a ranker already using conditional lexical and peer scores?'
def prepare():
    stamp=get(EXP/'crossfit_audit.json')
    assert stamp['source']==sha(ROOT/'small_ce.py') and stamp['rows']==16000
    for m in [cross,context]:
        assert get(ROOT/'cards'/(m.KEY+'.json'))['code_sha']==sha(Path(m.__file__))
    return context.prepare()
def features(ctx,t,fit,rows,ids):
    a=context.features(ctx,t,fit,rows,ids)
    b=cross.features(ctx[0][0],t,fit,rows,ids)
    assert np.array_equal(a[:,:,:46],b[:,:,:46])
    assert a.shape[2]==120 and b.shape[2]==61
    # Preserve CE position for subsequent cross-model comparisons.
    return np.concatenate([b,a[:,:,46:]],2)
if __name__=='__main__':start(sys.modules[__name__])
