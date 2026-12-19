"""Build category-stratified splits and aligned, length-matched tensors from offline tokens."""
from pathlib import Path
import json, hashlib
import numpy as np
BASE = Path(__file__).resolve().parent.parent
FROZEN = BASE / 'frozen_compare'
CACHE = BASE / 'finetune_v1/cache'
SEED = 304
LIMIT = 192

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    CACHE.mkdir(mode=0o700,exist_ok=False)
    ref = json.loads((BASE / 'results/verification.json').read_text())['sha256']
    sources = {name:sha(BASE/name) for name in ('data/catalog.json','data/train_gold.json')}
    assert all(ref[k]==v for k,v in sources.items())
    cats, queries = [json.loads((BASE/f).read_text()) for f in sources]
    lookup = {p['item_id']:i for i,p in enumerate(cats)}
    y = np.array([lookup[q['item_id']] for q in queries])
    assert len(lookup)==len(cats)==50000
    assert len(np.unique(y))==len(queries)==len(set(q['query_id'] for q in queries))==20000
    assert all(len(q['reviews'])==5 for q in queries)
    _,group = np.unique([json.dumps(q['category_path'],sort_keys=True) for q in queries],return_inverse=True)
    rng = np.random.default_rng(SEED)
    buckets = [[],[],[]]
    extra = 0
    for i in range(group.max()+1):
        ids = rng.permutation(np.flatnonzero(group==i))
        assert len(ids) in (20,35,190)
        a,b = len(ids)*8//10,len(ids)//10
        if len(ids)==35:
            b += extra % 2
            extra += 1
        for out, part in zip(buckets, (ids[:a],ids[a:a+b],ids[a+b:])):
            out.extend(part)
    assert sorted(sum(buckets,[]))==list(range(20000))
    assert list(map(len,buckets))==[16000,2000,2000]
    report=dict(seed=SEED, input_hash=sources,max_tokens=LIMIT,split={})
    for key, rows in zip(('train','valid','test'),buckets):
        rows = rng.permutation(rows)
        freqs=np.bincount(group[rows])
        assert len(freqs)==500 and freqs.min()>=2
        np.savez(CACHE/(key+'.npz'),idx=rows,target=y[rows],category=group[rows])
        report['split'][key]=dict(n=len(rows),categories=len(freqs),min_count=int(freqs.min()),
            max_count=int(freqs.max()),rows_hash=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest())
    print(report)
    # Preserve first/last special tokens. Share available query space among all five reviews.
    for source, pad, start, end in [('mlm',0,101,102),('ltg',3,1,2)]:
        wd=FROZEN/source/'work'
        lengths=np.load(wd/'lengths.npy')
        stream=np.fromfile(wd/'ids.bin',dtype=np.int32)
        offsets=np.r_[0,lengths.cumsum()]
        assert len(lengths)==170000 and offsets[-1]==len(stream)
        assert (stream[offsets[:-1]]==start).all() and (stream[offsets[1:]-1]==end).all()
        tokens=np.full((70000,LIMIT),pad,dtype=np.int32)
        lens=np.empty(70000,dtype=np.int32)
        for i in range(50000):
            n=min(lengths[i],LIMIT)
            tokens[i,:n]=stream[offsets[i]:offsets[i]+n]
            tokens[i,n-1]=end
            lens[i]=n
        for i in range(20000):
            rows=range(70000+i*5,70000+i*5+5)
            remain=LIMIT-6
            shares={}
            for j,s in enumerate(sorted(rows,key=lambda r:lengths[r])):
                shares[s]=min(int(lengths[s])-2, remain//(5-j))
                remain-=shares[s]
            row=tokens[50000+i]
            row[0]=start
            pos=1
            for s in rows:
                n=shares[s]
                row[pos:pos+n]=stream[offsets[s]+1:offsets[s]+1+n]
                row[pos+n]=end
                pos+=n+1
            lens[50000+i]=pos
        assert lens.max()<=LIMIT and lens.min()>=2
        np.save(CACHE/(source+'_ids.npy'),tokens)
        np.save(CACHE/(source+'_len.npy'),lens)
        report[source]=dict(ids_sha=sha(CACHE/(source+'_ids.npy')), lens_sha=sha(CACHE/(source+'_len.npy')),
            mean_query_tokens=float(lens[50000:].mean()),mean_doc_tokens=float(lens[:50000].mean()))
    Path('split.json').write_text(json.dumps(report,indent=2)+'\n')
    print("PREPARED")

if __name__=='__main__':
    main()
