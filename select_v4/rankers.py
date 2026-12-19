"""Hybrid scores and mining. Candidate scores use no labels. Labels only for the
training-negative mask and for computing held-out metrics."""
from pathlib import Path
import numpy as np
from dataio import read,write,check,hits,split,LEX,C,M,ranks_for,F
from evaluate import paired
import sys
ROOT=Path(__file__).resolve().parent
STORE=ROOT/'cache'
OUT=ROOT/'exports'
NEW=ROOT/'runs'

def lock():
    best=[]
    for m in ['clean_192','select_192','clean_384','select_384']:
        x=read(NEW/m/'result.json')
        assert x['config']['init']=='NomicBERT-2048 original'
        assert x['config']['train']==m.split('_')[0]
        assert x['best_epoch']==max(x['history'],key=lambda h:h['valid']['select']['10'])['epoch']
        if m.startswith('select'):
            best.append((x['history'][x['best_epoch']-1]['valid']['select']['10'],m))
        write(OUT/f'fit_{m}.json',x)
    name=max(best,key=lambda a:a[0])[1]
    path=OUT/'choice.json'
    cfg=dict(model=name,rule='maximize validation recall@10 among salience-trained Nomic models, prefer short ties',validation=best)
    if path.exists():assert read(path)['model']==name
    write(path,cfg)
    print('LOCKED',cfg,flush=True)

def models():
    return dict(mlm='mlm',dlm='dlm',ltg='ltg',nomic=read(OUT/'choice.json')['model'])
def rankings(part):
    tr=part=='train'
    if tr:
        a={'word':np.load(LEX/'word.npy',mmap_mode='r')[split(part)['idx']]}
    else:a=ranks_for(part)
    for key,m in models().items():
        d=NEW/m
        state=read(d/'result.json')
        ep=state['best_epoch']
        f=f'valid_select_{ep}.npy' if part=='valid' else f'{part}_select_rank.npy'
        a[key]=np.load(d/f)
    a['multi']=np.load(NEW/'multi'/f'{part}_single_rank.npy')
    for p in a.values():check(p)
    return a

def rrf(a,multi):
    keys=['word',*M]+(['multi'] if multi else [])
    wt=np.array([1.]+[1.5/(len(keys)-1)]*(len(keys)-1))
    v=(wt[:,None]/(60.+np.arange(1,201))).ravel()
    x=np.column_stack([a[m] for m in keys])
    result=np.empty_like(a['word'],dtype=np.int32);score=np.empty(result.shape,np.float64)
    for i,row in enumerate(x):
        products,ii=np.unique(row,return_inverse=True)
        s=np.bincount(ii,weights=v)
        pick=np.argsort(-s,kind='stable')[:200]
        result[i]=products[pick];score[i]=s[pick]
    check(result)
    return result,score

def mine():
    a=rankings('train')
    rank,sc=rrf(a,True)
    y=split('train')['target'];rng=np.random.default_rng(413)
    g=np.zeros((len(y),4),np.int32)
    for j,(gold,row) in enumerate(zip(y,rank)):
        wrong=row[row!=gold]
        g[j]=[gold,wrong[0],rng.choice(wrong[1:10]),rng.choice(wrong[10:30])]
    assert (g[:,0]==y).all() and (g[:,1:]!=y[:,None]).all()
    assert (np.diff(np.sort(g,axis=1),axis=1)>0).all()
    assert np.all((rank[:,:31,None]==g[:,None,1:]).any(1))
    # Every negative comes from the actual new retrieval run. No target ID from
    # the validation or test splits is consulted when sampling negatives.
    np.save(STORE/'negatives.npy',g)
    np.save(STORE/'mined_rank.npy',rank)
    prev=np.load(C/'groups.npy')[:,:16000,1:].transpose(1,0,2).reshape(len(y),-1)
    shared=int((g[:,1:,None]==prev[:,None,:]).any(2).sum())
    info=dict(training_queries=len(y),negatives=int(g[:,1:].size),not_in_previous_21=int(g[:,1:].size-shared),
              false_positives=int((rank[:,0]!=y).sum()),unique_products=len(np.unique(g[:,1:])))
    write(OUT/'mining.json',info)
    print('MINED',info,flush=True)

def score(k):
    a=rankings(k);prev=ranks_for(k);t=split(k)['target']
    report={}
    old=rrf(prev,False)[0]
    assert np.array_equal(old,np.load(C/(k+'_cand.npy')))
    def record(m,rank,ref):
        report[m]=dict(hits=hits(rank,t),reference=hits(ref,t),paired=paired(rank,ref,t))
    for key in M:record(key,a[key],prev[key])
    before=np.load(NEW/models()['nomic']/f'{k}_single_rank.npy')
    record('multi',a['multi'],a['nomic'])
    record('multi_learning',a['multi'],before)
    prev['nomic']=a['nomic']
    one=rrf(prev,False)[0]
    record('nomic_only_swap',one,old)
    plain=rrf(a,False)[0]
    record('new_four',plain,old)
    joint,sc=rrf(a,True)
    record('new_four_and_multi',joint,old)
    record('increment_multi',joint,plain)
    record('unadapted_multi',rrf(dict(a,multi=before),True)[0],plain)
    for key in ['mlm','dlm','ltg']:
        alternative=dict(a)
        alternative[key]=ranks_for(k)[key]
        record('increment_'+key,plain,rrf(alternative,False)[0])
    np.savez(STORE/f'{k}_hybrid.npz',cand=joint,rrf=sc,plain=plain,one=one)
    write(OUT/f'{k}_retrieval.json',report)
    print(k,{m:r['hits']['10'] for m,r in report.items()},flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='lock':lock()
        elif cmd=='mine':mine()
        else:score(cmd)
