"""Build train-only review permutations and per-review embeddings' token inputs.

Use the exact same leave-one-out term scores as the controlled experiment.
LTG consumes the original, case-preserving character spans with its own tokenizer.
No review strings are printed, stored in logs or transferred.
"""
import prepare_selected as prep
from prepare_selected import ROOT,DEST,BASE,split,read,write,V3,Tokenizer,transform,np,ProcessPoolExecutor
from compress import retain
from clean import pack_lists
import sys
def choose(seq,n,w,cont):
    if len(seq)<=n:return np.ones(len(seq),bool)
    a=np.asarray(seq)
    local=np.convolve(w[a],[.1,.2,.3,.6,1,.6,.3,.2,.1],mode='same')
    if len(local)!=len(a):return np.arange(len(a))<n
    local/=(1+.27*np.arange(len(a))/len(a))
    start=np.r_[0,np.flatnonzero(~cont[a[1:]])+1]
    size=np.diff(np.r_[start,len(a)])
    score=np.add.reduceat(local,start)/size
    take=np.zeros(len(a),bool)
    for k in np.argsort(-score,kind='stable'):
        if size[k]<=n:
            take[start[k]:start[k]+size[k]]=True;n-=size[k]
        if not n:break
    return take
def encode(inputs,limit,pad,cls,sep):
    out=np.full(limit,pad,np.int32);out[0]=cls
    left=limit-1-len(inputs);take=[0]*len(inputs)
    for j,p in enumerate(sorted(range(len(inputs)),key=lambda p:len(inputs[p]))):
        take[p]=min(len(inputs[p]),left//(len(inputs)-j));left-=take[p]
    count=1
    for q,n in zip(inputs,take):
        out[count:count+n]=q[:n];count+=n;out[count]=sep;count+=1
    return out,count
def worker(args):
    part,a,b=args
    ids=split(part)['idx'];is_train=part=='train'
    wp=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    ltg=Tokenizer.from_file(str(BASE/'frozen_compare/ltg/model/tokenizer.json'))
    for tok in [wp,ltg]:tok.no_padding();tok.no_truncation()
    cont=np.zeros(len(prep.CLASSIC),bool)
    for key,v in wp.get_vocab().items():cont[v]=key.startswith('##')
    w=prep.CLASSIC.copy()
    rows=[transform(r['text'],'clean') for j in ids[a:b] for r in prep.AT[j]['reviews']]
    caches={'single':[],'ltg0':[],'wp0':[]}
    if is_train:caches.update({f'{tok}{ep}':[] for ep in [1,2,3] for tok in ('ltg','wp')})
    rng=np.random.default_rng(48161+a)
    for j in range(0,len(rows),100):
        texts=rows[j:j+100];enc=wp.encode_batch(texts,add_special_tokens=False)
        pending=[]
        for r in range(0,len(texts),5):
            k=a+(j+r)//5
            if is_train:
                ix=prep.Q[k]
                m=prep.MATCH[ix]-np.isin(ix,prep.X[k]).astype(np.float32)
                w[ix]=np.clip((m+1)/(prep.FREQ[ix]+11)-prep.BG[ix],0,1)*prep.IDF[ix]*prep.KEEP[ix]
            seq=[x.ids for x in enc[r:r+5]]
            for s in seq:
                caches['single'].append(encode([retain(s,126,w,cont)],128,0,101,102))
            for ep in range(4 if is_train else 1):
                if ep==0:order=list(range(5))
                else:order=rng.permutation(5)[:rng.choice([3,4,5],p=[.15,.25,.60])].tolist()
                left=191-len(order);take={}
                for h,t in enumerate(sorted(order,key=lambda t:len(seq[t]))):
                    take[t]=min(len(seq[t]),left//(len(order)-h));left-=take[t]
                packed=[];spans=[]
                for p in order:
                    s=seq[p];n=take[p];mask=choose(s,n,w,cont)
                    selected=np.asarray(s,dtype=np.int32)[mask].tolist()
                    packed.append(selected)
                    ex=enc[r+p];offsets=ex.offsets;txt=texts[r+p]
                    # Recover original segments for LTG, avoiding decoding and re-encoding WordPiece IDs.
                    if mask.all():spans.append(txt)
                    else:
                        lim=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
                        spans.append(' '.join(txt[offsets[t][0]:offsets[u-1][1]] for t,u in lim))
                caches[f'wp{ep}'].append(encode(packed,192,0,101,102))
                pending.append((ep,spans))
            if is_train:w[ix]=prep.CLASSIC[ix]
        tokens=iter(ltg.encode_batch([s for _,spans in pending for s in spans],add_special_tokens=False))
        for e,spans in pending:
            caches[f'ltg{e}'].append(encode([next(tokens).ids for s in spans],192,3,1,2))
    return {k:(np.stack([x[0] for x in v]),np.array([x[1] for x in v],np.int32)) for k,v in caches.items()}
def main():
    prep.terms()
    for part in sys.argv[1:]:
        n=len(split(part)['idx'])
        with ProcessPoolExecutor(max_workers=7) as pool:
            chunks=list(pool.map(worker,[(part,j,min(n,j+400)) for j in range(0,n,400)]))
        for key in chunks[0]:
            x,l=[np.concatenate([z[key][d] for z in chunks]) for d in (0,1)]
            if key=='wp0':
                old=np.load((DEST if part=='train' else V3)/f'{part}_select_192.npz')
                assert np.array_equal(x,old['x']) and np.array_equal(l,old['l'])
            assert len(l)==n*(5 if key=='single' else 1)
            assert (x[np.arange(len(x)),l-1]==(2 if key.startswith('ltg') else 102)).all()
            file=DEST/f'{part}_{key}.npz'
            assert not file.exists()
            np.savez(file,x=x,l=l)
            print('INPUT',part,key,x.shape,round(l.mean(),2),flush=True)
if __name__=='__main__':main()
