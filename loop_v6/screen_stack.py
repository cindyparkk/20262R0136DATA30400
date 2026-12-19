"""Validation-only: full scoring in memory, with a replay of the unmodified reference."""
from safe import *
from stack_compare import anchor,first,block,predict_tree,term_fields,to_device,predict,torch,norm,digest
from matched_stack import top,verify
from aligned_fit import reload
from evaluate import paired
from reverse_eval import read

REF='trial_refit_cross_reverse'
TREE='trial_realigned'
ATTN='trial_dualce_deep'
def setup():
    guard()
    ref=get(EXP/'refreshed_cross.json')['reverse']
    assert ref['model']==sha(R/TREE/'model.txt')==get(EXP/'aligned_audit.json')['sha']
    assert get(EXP/(REF+'.json'))['scores']==ref['scores']
    t,fit,rows,cand,ids,order,x,frozen,prior=anchor(False)
    inv=np.argsort(order,1)
    assert np.array_equal(np.take_along_axis(ids,inv,1),cand)
    assert np.array_equal(ids,stage()['lam'])
    model,mu,sd=reload(R/ATTN/'model.pt')
    f,g=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    fixed=torch.from_numpy(f).cuda().half(),torch.from_numpy(g).cuda()
    def deep(a):
        return norm(predict(model,(to_device(a[:,:,:335].copy(),mu,sd),*fixed),order))
    assert np.array_equal(deep(x),frozen)
    def compute(z):
        guard()
        assert z.shape==(2000,200) and np.isfinite(z).all() and z.dtype==np.float32
        raw=np.take_along_axis(z,inv,1)
        a=x.copy()
        a[:,:,212:227]=first(x,raw)
        a[:,:,324:335]=block(x[:,:,324],raw)
        tree=predict_tree(R/TREE/'model.txt',a,order)
        attention=deep(a)
        return .5*(norm(tree)+attention),tree,attention
    raw,info=read('reverse')
    prior,tree,d=compute(raw)
    verify(REF,prior,ids)
    assert digest(prior)==ref['scores'] and digest(d)==ref['deep']
    initial=top(prior,ids)
    y=meta('valid')['target']
    assert r10(initial,y)==ref['hits'] and r10(top(tree,ids),y)==ref['tree_hits']
    controls={'reverse':initial,'initial':np.load(D/(TREE+'_top10.npy'))}
    stamp=dict(source=sha(Path(__file__)),tree=ref['model'],model=sha(R/ATTN/'model.pt'),
               parent=sha(EXP/(REF+'.json')),control=ref['scores'])
    def evaluate(z):
        mix,tree,attention=compute(z)
        result=top(mix,ids)
        comp={k:paired(result,v,y) for k,v in controls.items()}
        record=dict(**stamp,n=len(y),pairs=mix.size,inputs=digest(z),scores=digest(mix),deep=digest(attention),
                  hits=r10(result,y),tree_hits=r10(top(tree,ids),y),comparisons=comp)
        return record,mix
    return evaluate

def test():
    guard()
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.cuda.set_device(0)
    evaluate=setup()
    z,info=read('swapped')
    report,mix=evaluate(z)
    old=get(EXP/'refreshed_cross.json')['swapped']
    for k in ('hits','tree_hits','deep','scores'):assert report[k]==old[k]
    assert report['comparisons']['initial']==old['comparisons']['initial']
    print('screen_stack DONE',mix.size,report['hits'],flush=True)
if __name__=='__main__':test()
