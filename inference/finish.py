"""Reassemble shards with the exact catalog order, then run all remaining branches."""
from devices import *
import gc
def main():
    mixed='--mixed' in sys.argv
    if not mixed:assert all((HOME/f'part{j:02}.npz').exists() for j in range(20))
    w=choose()
    from entry import prepare
    from score3 import read_scores,digest
    from cpu_export import finish
    raw,pieces,test=prepare()
    del pieces
    import neural,assemble,torch
    ranks,vectors,cand,rr=neural.retrieve(raw,w)
    log('fused',len(cand),digest(cand))
    if mixed:
        from distributed import assemble as load_mixed
        scores=load_mixed(cand)
    else:scores=np.concatenate([read_scores(HOME/f'part{j:02}.npz',cand[j*1000:(j+1)*1000]) for j in range(20)])
    assert scores.shape==(*cand.shape,3)
    view,tax=assemble.additional(raw,cand)
    del raw
    gc.collect()
    torch.cuda.empty_cache()
    log('auxiliaries',view.shape,tax.shape)
    finish(test,ranks,vectors,cand,rr,scores,view,tax)

if __name__=='__main__':
    try:main()
    except BaseException as e:error(e);sys.exit(1)
