"""Change first or second out-of-fold scores while keeping the neural ranker's serving inputs fixed."""
from safe import *
from panel_data import panels,provenance
from stack_folds import read,parts,ARMS,dependencies
from first_swap import first
from window_shift import block,variant
from trial_relation import load
from long_rank import logits
from nested import digest
from stack_compare import predict_tree,recover,EARLY,REF,root,references
from evaluate6 import norm

MODES=('control','windowed','cascaded','realigned')
def key(mode):
    assert mode in MODES
    return 'trial_attention_'+mode

def sources():
    guard()
    return dict(oof=dependencies('realigned'),base=provenance('dualce'),pair=references('taxjoint')['pair'],
        frozen=sha(R/'trial_taxjoint/model.txt'),prior=sha(R/'trial_dualce_deep/model.pt'),
        code={k:sha(ROOT/(k+'.py')) for k in ('aligned_attention','aligned_fit','first_swap','window_shift',
            'stack_compare','term_fields','group_rank','fields_data','term_deep','trial_taxjoint')})

def swap(x,z,w,old=None):
    assert x.shape==(*z.shape,335) and w.shape==z.shape and x.dtype==z.dtype==w.dtype==np.float32
    for i in range(0,len(x),256):
        guard()
        k=slice(i,i+256)
        a=x[k]
        if old is not None:
            u,v=old
            assert np.array_equal(first(a,u[k]),a[:,:,212:227])
            assert np.array_equal(block(v[k],u[k]),a[:,:,324:335])
        a[:,:,212:227]=first(a,z[k])
        a[:,:,324:335]=block(w[k],z[k])
    assert np.array_equal(x[:,:,212],z) and np.array_equal(x[:,:,324],w)

def oof(x,y):
    t=meta('train')
    Z=np.empty(x.shape[:2],np.float32)
    W=np.empty_like(Z)
    count=np.zeros(16000,np.int8)
    p=0
    for tag in '0123':
        guard()
        fit,held,ids=parts(tag)
        match=ids==t['target'][held,None]
        keep=match.any(1)
        q=p+int(keep.sum())
        assert np.array_equal(match[keep].argmax(1),y[p:q])
        base=np.load(V1/'cache'/('fold'+tag+'_features.npy'),mmap_mode='r')
        assert np.array_equal(x[p:q,:,:126],base[keep])
        Z[p:q]=read('strict',tag,fit,held,ids)[keep]
        W[p:q]=read('window_fold',tag,fit,held,ids)[keep]
        count[held]+=1
        p=q
        print('aligned OOF',tag,p,flush=True)
    assert p==15230==len(y) and (count==1).all()
    return x[:,:,212].copy(),x[:,:,324].copy(),Z,W

def serving(v,order,cfg):
    guard()
    t=meta('train')
    fit=np.arange(16000)
    rows=meta('valid')['idx']
    ids=stage()['lam']
    cand=stage()['cand']
    assert np.array_equal(np.take_along_axis(cand,order,1),ids)
    rev=np.argsort(order,1)
    before,spec=load('valid',ids)
    ce2,sig2=variant('review',spec,rev)
    upper,sig1=logits('both')
    assert [sig1,sig2]==cfg['pair']
    z=np.take_along_axis(upper,rev,1)
    swap(v,z,ce2,(v[:,:,212].copy(),np.take_along_axis(before,rev,1)))
    base=predict_tree(R/'trial_dualce/model.txt',v,order)
    deep=recover(base,EARLY,ids)
    extra=root.extra(root.prepare(),t,fit,rows,cand)
    full=np.concatenate([v,extra],axis=2)
    tree=predict_tree(R/'trial_taxjoint/model.txt',full,order)
    assert np.array_equal(deep,recover(tree,REF,ids))
    assert np.array_equal(.5*(norm(tree)+deep),np.load(D/(REF+'_scores.npy')))
    return ids,deep,tree,digest(full)

def prepare():
    cfg=sources()
    x,y,v,order,s,f,sv,fv=panels('dualce')
    inputs=oof(x,y)
    ids,deep,tree,proof=serving(v,order,cfg)
    assert cfg==sources()
    return (x,y,v,order,s,f,sv,fv),inputs,(ids,deep,tree,proof),cfg

def choose(inputs,mode):
    z,w,Z,W=inputs
    assert mode in MODES
    return (Z if 'strict' in ARMS.get(mode,()) else z,
            W if 'window_fold' in ARMS.get(mode,()) else w)

def test():
    guard()
    g=np.random.default_rng(733)
    x=g.standard_normal((259,200,335),dtype=np.float32)
    z,w,Z,W=g.normal(size=(4,259,200)).astype(np.float32)
    swap(x,z,w)
    orig=x.copy()
    old=(z,w)
    for mode in (*MODES,'control'):
        a,b=choose((z,w,Z,W),mode)
        swap(x,a,b,old)
        assert np.array_equal(x[:,:,:212],orig[:,:,:212])
        assert np.array_equal(x[:,:,227:324],orig[:,:,227:324])
        assert np.array_equal(x[:,:,212:227],first(orig,a))
        assert np.array_equal(x[:,:,324:],block(b,a))
        old=a,b
    assert np.array_equal(orig,x)
    print('all four OOF inputs, row boundaries and exact reversal PASS')
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
