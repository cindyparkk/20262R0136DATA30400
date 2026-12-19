"""Pick product-related passages before truncation, keeping words and order intact."""
from salience import *
def retain(seq,n,w,subword):
    if len(seq)<=n:return seq
    a=np.asarray(seq)
    local=np.convolve(w[a],[.1,.2,.3,.6,1,.6,.3,.2,.1],mode='same')
    if len(local)!=len(a):return seq[:n]
    local/=(1+.27*np.arange(len(a))/len(a))
    start=np.r_[0,np.flatnonzero(~subword[a[1:]])+1]
    size=np.diff(np.r_[start,len(a)])
    score=np.add.reduceat(local,start)/size
    take=np.zeros(len(a),bool)
    for k in np.argsort(-score,kind='stable'):
        if size[k]<=n:
            take[start[k]:start[k]+size[k]]=True;n-=size[k]
        if not n:break
    return a[take].tolist()
def run(part):
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    tok.no_padding();tok.no_truncation()
    w=weights()
    cont=np.zeros(len(w),bool)
    for key,i in tok.get_vocab().items():
        cont[i]=key.startswith('##')
    raw=read(BASE/'data/train_gold.json')
    idx=split(part)['idx']
    rows=[transform(u['text'],'clean') for i in idx for u in raw[i]['reviews']]
    out={width:[] for width in (192,256,384)}
    for j in range(0,len(rows),200):
        ids=[a.ids for a in tok.encode_batch(rows[j:j+200],add_special_tokens=False)]
        for k in range(0,len(ids),5):
            seq=ids[k:k+5]
            for width in out:
                take=[0]*5;left=width-6
                for g,r in enumerate(sorted(range(5),key=lambda r:len(seq[r]))):
                    take[r]=min(len(seq[r]),left//(5-g));left-=take[r]
                trimmed=[retain(a,b,w,cont) for a,b in zip(seq,take)]
                out[width].append(pack_lists(trimmed,width))
    for width,values in out.items():
        x=np.stack([v for v,l in values]);l=np.asarray([l for v,l in values],np.int32)
        assert (x[:,0]==101).all() and (x[np.arange(len(idx)),l-1]==102).all()
        print(part,width,l.mean(),flush=True)
        np.savez(CACHE/f'{part}_select_{width}.npz',x=x,l=l)
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
