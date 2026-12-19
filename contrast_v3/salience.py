"""Estimate wordpiece transfer to the true product using the 16k train pairs only."""
from clean import *
import scipy.sparse as sp
def binary(a):
    i,j=np.where(a>102)
    mat=sp.csr_matrix((np.ones(len(i),np.float32),(i,a[i,j])),shape=(len(a),30528))
    mat.data.fill(1)
    return mat
def weights():
    t=split('train')
    q=binary(np.load(CACHE/'train_clean_384.npz')['x'])
    docs=binary(np.load(F/'cache/mlm_ids.npy')[:50000])
    df=np.asarray(docs.sum(0)).ravel()
    freq=np.asarray(q.sum(0)).ravel()
    match=np.asarray(q.multiply(docs[t['target']]).sum(0)).ravel()
    frac=(match+1.0)/(freq+12.)
    idf=np.log(50001/(1+df))
    w=np.clip(frac-df/50000,0,1)*np.minimum(idf,6)
    w[:103]=0;w[df<3]=0
    return w
def window(seq,n,w):
    if len(seq)<=n:return seq
    s=w[np.asarray(seq)]
    a=np.r_[0.,np.cumsum(s)]
    val=a[n:]-a[:-n]
    pos=np.argmax(val/(1.+.22*np.arange(len(val))/len(val)))
    return seq[pos:pos+n]
def prune(seq,n,w):
    if len(seq)<=n:return seq
    s=w[np.asarray(seq)]
    local=np.convolve(s,[.1,.2,.3,.6,1,.6,.3,.2,.1],mode='same')
    if len(local)!=len(s):return seq[:n]
    keep=np.argsort(-local/(1.+.25*np.arange(len(s))/len(s)),kind='stable')[:n]
    return [seq[i] for i in sorted(keep)]
def main(part):
    w=weights()
    p=np.load(CACHE/f'{part}_clean_384.npz')
    for mode,choose in [('window',window),('prune',prune)]:
        arr=[];lens=[]
        for row,n in zip(p['x'],p['l']):
            ends=np.flatnonzero(row[:n]==102)
            if len(ends)!=5:
                raise ValueError('unexpected number of separators')
            seq=[row[a+1:b].tolist() for a,b in zip(np.r_[0,ends[:-1]],ends)]
            take=[0]*5;left=186
            for j,r in enumerate(sorted(range(5),key=lambda r:len(seq[r]))):
                take[r]=min(len(seq[r]),left//(5-j));left-=take[r]
            trimmed=[choose(a,b,w) for a,b in zip(seq,take)]
            x,l=pack_lists(trimmed,192)
            arr.append(x);lens.append(l)
        lens=np.asarray(lens,dtype=np.int32)
        ref=np.load(CACHE/f'{part}_clean_192.npz')
        assert np.array_equal(lens,ref['l'])
        np.savez(CACHE/f'{part}_{mode}_192.npz',x=np.stack(arr),l=lens)
        print(part,mode,len(lens),'changed rows',int((np.stack(arr)!=ref['x']).any(1).sum()),flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:main(part)
