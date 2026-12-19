"""Length-matched selected versus paired inputs for the upper-layer CE."""
from safe import *
import long_windows as lw
from length_audit import tokenizer,catalog,queries
from window_audit import check_prefix
import socket

def sources():
    return {n:sha(ROOT/n) for n in ('long_check.py','long_windows.py','long_window.cpp','long_window.so','length_audit.py','ce_tax.py')}

def prepare(tag):
    guard()
    assert socket.gethostname().split('.')[0] in ('ai5','ai8')
    assert tag in ('train','valid')
    i=meta(tag)['idx']
    tok=tokenizer()
    docs=catalog(tok)
    df=np.zeros(30528,np.int32)
    for d in docs:df[np.unique(d)]+=1
    active=np.zeros(len(df),bool)
    for k in np.flatnonzero(df):
        if k>103 and any(c.isalnum() for c in tok.id_to_token(int(k))):active[k]=True
    w=np.zeros(30528,np.float32)
    w[active]=5.*np.rint(20.*np.maximum(0.,np.log(50001./(1.+df[active]))-1.5))
    raw=np.load(V1/'cache/input.npz')
    d=raw['d']
    assert np.array_equal(raw['dlen'],d.astype(bool).sum(1))
    assert d.shape==(50000,256)
    expected=np.zeros_like(d)
    for j,seq in enumerate(docs):
        n=min(len(seq),255)
        expected[j,:n]=seq[:n]
        expected[j,n]=102
    assert np.array_equal(expected,d)
    c=BASE/'contrast_v3/cache'
    clean=np.load(c/f'{tag}_clean_384.npz')['x']
    select=np.load((V4/'cache' if tag=='train' else c)/f'{tag}_select_384.npz')['x']
    assert clean.shape==select.shape==(len(i),384)
    for a in (clean,select):
        assert (np.sum(a==102,1)==5).all()
        assert np.array_equal(a!=0,np.arange(384)[None,:]<(a!=0).sum(1)[:,None])
    seqs=queries(tok,i)
    obj=lw.Blocks(seqs,docs,w)
    return obj,clean,select,np.pad(d,((0,0),(1,0)),constant_values=101)

def generate(data,qi,di,mode):
    assert mode in ('product','both','control')
    obj,clean,select,docs=data
    raw,length=obj.make(qi,di,0)
    check_prefix(obj,raw,length,qi,di,clean,docs)
    assert not raw[:,640:].any()
    if mode=='control':new=raw.copy()
    else:
        new,l=obj.make(qi,di,3 if mode=='both' else 1)
        assert np.array_equal(l,length)
    # Word selection can leave a quota unfilled or redistribute positions across
    # long reviews. Preserve the original review block in those cases.
    keep=(clean[qi]==102)!=(select[qi]==102)
    keep=keep.any(1)
    want=(select[qi]!=0).sum(1)
    for j in np.flatnonzero(want!=length[:,0]):
        a,b=length[j];n=int(want[j])
        assert keep[j] and n+b<=640
        for mat in (raw,new):
            doc=mat[j,a:a+b].copy()
            mat[j,n:]=0
            mat[j,n:n+b]=doc
        length[j,0]=n
    left=np.arange(648)[None,:]<length[:,0:1]
    rows,pos=np.where(left)
    raw[rows,pos]=select[qi[rows],pos]
    if mode!='both':new[rows,pos]=raw[rows,pos]
    else:
        use=left&keep[:,None]
        new[use]=raw[use]
    assert np.array_equal(raw[np.arange(len(qi))[:,None],length[:,0,None]+np.arange(256)[None,:]],docs[di,1:])
    assert np.array_equal(new[rows,pos]==102,raw[rows,pos]==102)
    assert np.array_equal(new!=0,raw!=0)
    diff=new!=raw
    return new[:,:640],length,diff.any(1),(diff&left).any(1),(diff&~left).any(1)

def check_train():
    guard()
    data=prepare('train')
    rows=np.arange(16000)
    gold=meta('train')['target']
    p=np.load(V5/'cache/spread_groups.npy')
    assert np.array_equal(p[:,0],gold) and p.shape==(16000,4)
    check(p)
    counts=[]
    for mode in ('control','product','both'):
        tally=np.zeros((4,3),np.int64)
        for k in range(0,len(rows),256):
            guard()
            qi=rows[k:k+256].repeat(4);di=p[k:k+256].ravel()
            result=generate(data,qi,di,mode)
            diff=np.stack(result[2:],axis=1)
            tally+=diff.reshape(-1,4,3).sum(0)
            assert np.array_equal((result[0]!=0).sum(1),result[1].sum(1))
        counts.append(tally)
    assert not counts[0].any() and not counts[1][:,1].any()
    assert np.array_equal(counts[1][:,2],counts[2][:,2])
    stamp=dict(n=len(rows),pairs=p.size,changed=[t.tolist() for t in counts],code=sources())
    out=EXP/'long_check.json'
    if out.exists():assert get(out)==stamp
    else:save(out,stamp)
    print('640 matched-length inputs and controls PASS',len(rows),p.size,[t.sum(0).tolist() for t in counts])
if __name__=='__main__':check_train()
