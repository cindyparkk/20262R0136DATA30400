from pathlib import Path
import json,hashlib
import numpy as np
from folds import R,F
BASE=R.parent
C=R/'cache'
E=R/'exports'
RUN=R/'runs'
M=('mlm','dlm','ltg','nomic')
LEX=BASE/'frozen_compare/mlm/work'
def read(p): return json.loads(p.read_text())
def write(p,s):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)
def split(k): return dict(np.load(F/'cache'/(k+'.npz')))
def subset(k):
    if k.startswith('fold'):
        part=np.load(C/'folds.npy')
        train=split('train')
        mask=part==int(k[-1])
        return {a:b[mask] for a,b in train.items()}, {a:b[~mask] for a,b in train.items()}
    assert k in ('valid','test')
    return split(k),split('train')
def hits(candidates,target):
    hit=candidates==target[:,None]
    return {str(k):int(hit[:,:k].any(1).sum()) for k in (1,10,30,50,100,200) if k<=candidates.shape[1]}
def check(c,n=200):
    assert c.ndim==2 and c.shape[1]==n and np.issubdtype(c.dtype,np.integer)
    assert c.min()>=0 and c.max()<50000 and (np.diff(np.sort(c,axis=1),axis=1)>0).all()
def ranks_for(k):
    info,trained=subset(k)
    assert not np.intersect1d(info['target'],trained['target']).size
    idx=info['idx']
    ranks={a:np.load(LEX/(a+'.npy'),mmap_mode='r')[idx] for a in ['word','bm25','char4']}
    for m in M:
        if k.startswith('fold'):
            ranks[m]=np.load(RUN/m/(k+'_pred.npy'))
        else:
            best=read(F/'runs'/m/'result.json')['best_epoch']
            path=f'valid_{best}.npy' if k=='valid' else 'tuned_test.npy'
            ranks[m]=np.load(F/'runs'/m/path)
    for mat in ranks.values(): check(mat)
    return ranks

def make_candidates(k):
    info,_=subset(k)
    ranks=ranks_for(k)
    lists=['word',*M]
    weights=np.array([1.,.375,.375,.375,.375])
    val=(weights[:,None]/(60.+np.arange(1,201))).ravel()
    mat=np.concatenate([ranks[m] for m in lists],axis=1)
    cand=np.empty_like(ranks['word'])
    score=np.empty_like(cand,dtype='float64')
    for i,row in enumerate(mat):
        items,inv=np.unique(row,return_inverse=True)
        sc=np.bincount(inv,weights=val)
        top=np.argsort(-sc,kind='stable')[:200]
        cand[i]=items[top]
        score[i]=sc[top]
    check(cand)
    summary={'size':len(cand)}
    if k!='test':
        summary['hits']=hits(cand,info['target'])
        if k=='valid': assert summary['hits']==read(F/'exports/validation.json')['valid']['word_plus_all_four']
    np.save(C/(k+'_cand.npy'),cand)
    np.save(C/(k+'_rrf.npy'),score)
    write(C/(k+'_cand.json'),summary)
    print('CANDIDATES',k,summary,flush=True)
if __name__=='__main__':
    import sys
    for key in sys.argv[1:]:
        make_candidates(key)
