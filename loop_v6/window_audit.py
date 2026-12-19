"""Training-only content retention check with hard wrong pairs and an exact length control."""
from safe import *
from key_windows import Blocks, test
import socket

def source():
    return {n:sha(ROOT/n) for n in ['key_windows.py','key_window.cpp','key_window.so','length_audit.py','window_audit.py']}

def prepare(rows):
    from length_audit import tokenizer, catalog, queries
    guard()
    assert socket.gethostname().split('.')[0] in ['ai5','ai8']
    tok=tokenizer()
    docs=catalog(tok)
    pieces=queries(tok,rows)
    df=np.zeros(30528,np.int32)
    for d in docs:df[np.unique(d)]+=1
    active=np.zeros(len(df),bool)
    for i in np.flatnonzero(df):
        if i>103 and any(c.isalnum() for c in tok.id_to_token(int(i))):active[i]=True
    w=np.zeros(30528,np.float32)
    w[active]=5.*np.rint(20.*np.maximum(0.,np.log(50001./(1.+df[active]))-1.5))
    rare=active&(df>1)&(df<=500)
    return Blocks(pieces,docs,w),rare

def check_prefix(blocks,x,lens,qi,di,qbase,dbase):
    lengths=lens.sum(1)
    # Verify all row alignments and exact truncation against the encoder's input.
    for i,(a,b) in enumerate(zip(qi,di)):
        n,m=lens[i]
        assert np.array_equal(x[i,:n],qbase[a,:n])
        assert np.array_equal(x[i,n:n+m],dbase[b,1:m+1])
        assert not np.any(x[i,lengths[i]:])

def retention(blocks,rare,qi,di,mode,qbase,dbase):
    result=np.empty(len(qi),np.int32)
    for j in range(0,len(qi),2048):
        guard()
        i,k=qi[j:j+2048],di[j:j+2048]
        x,lens=blocks.make(i,k,mode)
        if mode==0:check_prefix(blocks,x,lens,i,k,qbase,dbase)
        for h,((n,m),row) in enumerate(zip(lens,x)):
            left=row[:n]
            right=row[n:n+m]
            result[h+j]=len(set(left[rare[left]])&set(right[rare[right]]))
    return result

def main():
    from length_audit import inputs
    guard()
    test()
    result=EXP/'window_audit.json'
    assert not result.exists()
    stats=get(EXP/'length_audit.json')
    assert stats['source']==sha(ROOT/'length_audit.py') and stats['n']==16000
    t=meta('train')
    blocks,rare=prepare(t['idx'])
    docs,qs=inputs()
    q=np.arange(16000)
    y=t['target']
    ranks=np.load(V5/'cache/oof.npy',mmap_mode='r')
    check(ranks)
    folds=np.load(V1/'cache/folds.npy')
    for j in range(4):assert np.array_equal(ranks[folds==j],np.load(V1/'cache'/f'fold{j}_cand.npy'))
    # Use the first wrong candidate in each OOF list, only for diagnostic comparison.
    hard=np.where(y==ranks[:,0],ranks[:,1],ranks[:,0])
    assert (hard!=y).all()
    qi=np.r_[q,q]
    di=np.r_[y,hard]
    rows=[]
    for mode in range(4):
        guard()
        values=retention(blocks,rare,qi,di,mode,qs,docs)
        pos,neg=np.split(values,2)
        if mode==0:
            assert pos.sum()==stats['shared'][1]
            before=pos
            wrong=neg
        assert pos.sum()<=stats['shared'][0]
        item=dict(mode=mode,full=stats['shared'][0],positive=int(pos.sum()),hard=int(neg.sum()),
             positives_gained=int((pos>before).sum()),positives_lost=int((pos<before).sum()),
             nonzero_gained=int(((pos>0)&(before==0)).sum()),nonzero_lost=int(((pos==0)&(before>0)).sum()),
             margin_gain=int(((pos-neg)>(before-wrong)).sum()),margin_loss=int(((pos-neg)<(before-wrong)).sum()))
        print('window control',item,flush=True)
        rows.append(item)
    save(result,dict(n=16000,sources=source(),rows=rows))
if __name__=='__main__':main()
