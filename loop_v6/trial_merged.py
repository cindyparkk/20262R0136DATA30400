"""Compare the multi-view retriever after lexical, peer and CE conditioning."""
from safe import *
from tree_seven import start
import trial_integrated as combined
import trial_views as views

KEY='trial_merged'
SOURCES=sorted(set(combined.SOURCES+views.SOURCES))
HYPOTHESIS='Does review-level supervision add information after a CE and peer calibration?'

def prepare():
    for m in [combined,views]:
        card=get(ROOT/'cards'/(m.KEY+'.json'))
        assert card['reviewed'] and card['code_sha']==sha(Path(m.__file__))
        assert card['training_data']=='train_only' and card['split']=='valid'
    audit=get(EXP/'view_audit.json')
    replay=get(EXP/'view_replay.json')
    assert audit['source']==sha(ROOT/'view_dual.py') and audit['rows']==16000
    assert replay['script']==sha(ROOT/'view_replay.py') and replay['max_difference']<1.e-5
    return combined.prepare()

def features(ctx,t,fit,rows,ids):
    a=combined.features(ctx,t,fit,rows,ids)
    b=views.features(ctx[0][0],t,fit,rows,ids)
    assert (a.shape[2],b.shape[2])==(135,84)
    assert np.array_equal(a[:,:,:61],b[:,:,:61])
    return np.concatenate([a,b[:,:,61:]],axis=2)

if __name__=='__main__':start(sys.modules[__name__])
