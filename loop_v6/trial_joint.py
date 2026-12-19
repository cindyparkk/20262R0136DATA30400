"""Combine two separately measured mechanisms before fitting the ranker."""
from safe import *
from tree_seven import start
import trial_period as period
import trial_term as term

KEY='trial_joint'
SOURCES=term.SOURCES+period.SOURCES
HYPOTHESIS='Are lexical term likelihood and review year compatibility complementary under fixed fusion?'
def prepare():return term.prepare(),period.prepare()
def features(ctx,t,fit,rows,a):
    first=term.features(ctx[0],t,fit,rows,a)
    second=period.features(ctx[1],t,fit,rows,a)
    assert first.shape[2]==28 and second.shape[2]==18
    return np.concatenate([first,second],axis=-1)
if __name__=='__main__':start(sys.modules[__name__])
