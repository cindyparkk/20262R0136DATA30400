"""Replay the mixed-GPU run with the same query boundaries and one shared candidate matrix."""
import sys
from devices import *
import score3

N = 19858
TARGET = "08fad8f591338c75ae2185f0b865f0718e052d72387e8e3225f4dc30224404ff"
CAND = HOME/'candidates.npy'

def manifest():
    rows=get(HOME/'layout.json')['batches']
    seen=np.zeros(N,dtype=np.int32)
    for x in rows:
        start,stop=x['start'],x['stop']
        assert 0<=start<stop<=N and x['devices']>=1 and x['budget'] in (12288,24576)
        assert (stop-start==1000 if x['devices']>1 else stop-start<=100)
        seen[start:stop]+=1
    assert (seen==1).all()
    return rows

def check_candidates(cand):
    assert cand.shape==(N,200) and cand.dtype==np.int32
    check(cand)
    key=score3.digest(cand)
    log('candidate_order',key,'reference_match',key==TARGET)
    if os.environ.get('STRICT_REPLAY')=='1' and key!=TARGET:
        raise RuntimeError('Reference candidate order differs. Check GPU, libraries and index batches.')

def prepare_candidates():
    import entry,neural
    w=choose()
    raw,pieces,test=entry.prepare()
    _,_,cand,_=neural.retrieve(raw,w)
    check_candidates(cand)
    if CAND.exists():assert np.array_equal(cand,np.load(CAND))
    else:persist(CAND,cand)

def segment(r):
    return HOME/("batch_%05d.npz"%r['start'])

def score(group,slot,total):
    """A group fixes the GPU family, number of devices and token budget."""
    import copy
    import neural as n,torch,entry as e
    blocks=[r for r in manifest() if r['group']==group]
    assert blocks and 0<=slot<total<=len(blocks)
    w=choose()
    cfg=blocks[0]
    assert all((r['devices'],r['budget'])==(cfg['devices'],cfg['budget']) for r in blocks)
    if os.environ.get('STRICT_REPLAY')=='1':
        assert w==cfg['devices'] and all(cfg['gpu'] in torch.cuda.get_device_name(i) for i in range(w))
    cand=np.load(CAND)
    check_candidates(cand)
    todo=blocks[slot::total]
    if cfg['devices']==1:
        torch.set_num_threads(1)
    original=n.batches
    n.batches=lambda length,budget:original(length,cfg['budget'] if budget==12288 else budget)
    base=score3.networks(n)
    docs=n.length_audit.catalog(n.wordpiece())
    models=[[copy.deepcopy(m).to('cuda:'+str(i)) for m in base] for i in range(w)]
    del base
    e.prep.CLASSIC=np.load(BASE/'contrast_v3/cache/term_weights.npy')
    assert score3.digest(e.prep.CLASSIC)==get(V4/'exports/prepare.json')['hash']
    e.prep.AT=e.queries()
    e.make_views.worker=lambda batch:{}
    for r in todo:
        guard()
        bounds=(r['start'],r['stop'])
        src=cand[slice(*bounds)]
        dst=segment(r)
        if not dst.exists():
            raw,pieces=e.prepare_batch(bounds)
            z=score3.compute(n,models,docs,raw,pieces,src)
            score3.store_scores(dst,z,src)
        score3.read_scores(dst,src)

def assemble(cand):
    check_candidates(cand)
    assert np.array_equal(np.load(CAND),cand)
    result=np.empty((N,200,3),dtype=np.float32)
    for r in manifest():
        sl=slice(r['start'],r['stop'])
        result[sl]=score3.read_scores(segment(r),cand[sl])
    assert np.isfinite(result).all()
    return result

if __name__=='__main__':
    try:
        guard()
        if sys.argv[1]=='candidates':prepare_candidates()
        elif sys.argv[1]=='worker':score(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
        elif sys.argv[1]=='groups':
            from collections import Counter
            print(dict(Counter(x['group'] for x in manifest())))
        else:raise ValueError('Use candidates, worker or groups')
    except BaseException as exc:error(exc);sys.exit(1)
