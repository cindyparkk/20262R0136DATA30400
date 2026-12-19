"""Official inference, using isolated files and immutable models from the selected run."""
from safe import *
import socket, subprocess, importlib, traceback, gc
from concurrent.futures import ProcessPoolExecutor
from clean import normalize,pack_lists
from compress import retain
from tokenizers import Tokenizer
import prepare_selected as prep
import make_views
from source_data import queries, catalog, N
HOME=Path(__file__).resolve().parent
KEY='shape_rank'
def log(*v):print('OFFICIAL',time.strftime('%H%M%S',time.gmtime()),*v,flush=True)
def err(exc):
    print('FAILED',type(exc).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)][-8:],flush=True)
def wordpiece():
    t=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    t.no_padding();t.no_truncation()
    return t
def prepare_batch(bounds):
    try:
        a,b=bounds
        out=make_views.worker(('official',a,b))
        t=wordpiece()
        w=prep.CLASSIC
        cont=np.zeros(len(w),bool)
        for k,i in t.get_vocab().items():cont[i]=k.startswith('##')
        raw=[normalize(r['text']) for q in prep.AT[a:b] for r in q['reviews']]
        seq=[s.ids for s in t.encode_batch(raw,add_special_tokens=False)]
        pieces=[seq[j:j+5] for j in range(0,len(seq),5)]
        def trim(row):
            take=[0]*5;left=378
            for i,k in enumerate(sorted(range(5),key=lambda k:len(row[k]))):
                take[k]=min(len(row[k]),left//(5-i));left-=take[k]
            return pack_lists([retain(x,n,w,cont) for x,n in zip(row,take)],384)[0]
        for k in list(out):
            x,l=out[k]
            assert np.array_equal((x!=(3 if k=='ltg0' else 0)).sum(1),l)
            out[k]=x
        out['clean']=np.stack([pack_lists(row,384)[0] for row in pieces])
        out['select']=np.stack([trim(row) for row in pieces])
        return out,pieces
    except Exception as e:
        err(e);raise RuntimeError('offline preprocessing') from None
def prepare():
    guard()
    assert not (HOME/'2025320572_final.csv').exists()
    ref=get(EXP/(KEY+'.json'))
    assert ref['winner']=='complete_repeat' and ref['arms'][ref['winner']]['hits']==1643
    assert ref['training']['complete']['model']==sha(R/'shape_rank/complete.pt')
    test=queries()
    log('verified',N,len(catalog()),ref['arms'][ref['winner']]['hits'])
    prep.CLASSIC=np.load(BASE/'contrast_v3/cache/term_weights.npy')
    assert hashlib.sha256(prep.CLASSIC.tobytes()).hexdigest()==get(V4/'exports/prepare.json')['hash']
    prep.AT=test
    make_views.split=lambda part:dict(idx=np.arange(len(prep.AT)))
    chunks=[]
    with ProcessPoolExecutor(6) as pool:
        for j,chunk in enumerate(pool.map(prepare_batch,[(i,min(i+400,len(prep.AT))) for i in range(0,len(prep.AT),400)])):
            chunks.append(chunk)
            if j%10==0:log('tokens',j)
    rows=[q for c in chunks for q in c[1]]
    result={}
    for k in chunks[0][0]:
        x=np.concatenate([c[0][k] for c in chunks])
        result[k]=x
    del prep.AT,chunks
    assert all((result[k]==102).sum(1).min()==5 and (result[k]==102).sum(1).max()==5 for k in ['clean','select','wp0'])
    assert len(rows)==N
    log('inputs_checked',len(rows))
    return result,rows,test
