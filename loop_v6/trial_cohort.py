"""Joint lexical translation, independent review consistency and peer-score calibration."""
from safe import *
from tree_seven import start
import trial_consistency as agree
import trial_hub as bank
import trial_translate as lexical
from feature import get as sparse
KEY='trial_cohort'
SOURCES=sorted(set(agree.SOURCES+bank.SOURCES+lexical.SOURCES))
HYPOTHESIS='Does one learned ranker benefit jointly from indirect word matches, peer calibration and agreement?'

def prepare():
    for m in (agree,bank,lexical):
        card=get(ROOT/'cards'/(m.KEY+'.json'))
        assert card['reviewed'] and card['code_sha']==sha(Path(m.__file__))
    ctx=lexical.prepare()
    single=sparse('single')
    single.data.fill(1.)
    return ctx,single

def features(ctx,t,fit,rows,ids):
    extended,single=ctx
    joint=extended[0]
    a=lexical.features(extended,t,fit,rows,ids)
    b=bank.features(joint,t,fit,rows,ids)
    c=agree.features((joint,single),t,fit,rows,ids)
    assert np.array_equal(a[:,:,:46],b[:,:,:46]) and np.array_equal(a[:,:,:46],c[:,:,:46])
    out=np.concatenate([a,b[:,:,46:],c[:,:,46:]],axis=2)
    assert out.shape==(*ids.shape,120)
    return out
if __name__=='__main__':start(sys.modules[__name__])
