"""Reusable query encoder input for a fitted Nomic tokenizer and salience vector."""
import numpy as np
from clean import transform,pack_lists
from compress import retain
def prepare(tokenizer,term_weights):
    tokenizer.no_truncation()
    tokenizer.no_padding()
    cont=np.zeros(len(term_weights),bool)
    for key,i in tokenizer.get_vocab().items():cont[i]=key.startswith('##')
    def encode(reviews,width=192):
        assert len(reviews)==5 and width in (192,256,384)
        seq=[s.ids for s in tokenizer.encode_batch([transform(r,'clean') for r in reviews],add_special_tokens=False)]
        take=[0]*5;left=width-6
        for j,r in enumerate(sorted(range(5),key=lambda r:len(seq[r]))):
            take[r]=min(len(seq[r]),left//(5-j))
            left-=take[r]
        filtered=[retain(s,n,term_weights,cont) for s,n in zip(seq,take)]
        return pack_lists(filtered,width)
    return encode
if __name__=='__main__':
    from salience import weights,Tokenizer,BASE,split,read,CACHE
    w=weights()
    np.save(CACHE/'term_weights.npy',w)
    encode=prepare(Tokenizer.from_file(str(BASE/'model/tokenizer.json')),w)
    q=read(BASE/'data/train_gold.json')
    for k in ('valid','test'):
        ids=split(k)['idx']
        for width in (192,256,384):
            ref=np.load(CACHE/f'{k}_select_{width}.npz')
            arr=ref['x'];lens=ref['l']
            for i in np.random.default_rng(304).choice(len(ids),64,replace=False):
                a,n=encode([r['text'] for r in q[ids[i]]['reviews']],width)
                assert np.array_equal(a,arr[i]) and n==lens[i]
        print('preprocessing verified',k,3*64)
