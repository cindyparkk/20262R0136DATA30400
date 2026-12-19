"""Keep each review's original quota, prioritizing coherent matches in the other document."""
from safe import *
import ctypes as ct
from itertools import chain

def acquire():
    binary=ROOT/('long_window.dylib' if sys.platform=='darwin' else 'long_window.so')
    src=ROOT/'long_window.cpp'
    assert get(Path(str(binary)+'.sha256'))=={p.name:sha(p) for p in (src,binary)}
    func=ct.CDLL(str(binary)).windows
    func.argtypes=[ct.c_int]*2+[ct.c_void_p]*9
    func.restype=None
    return func

def flatten(values):
    sizes=np.fromiter(map(len,values),dtype=np.int64)
    assert len(sizes)>0 and sizes.min()>=0 and sizes.max()<1000000
    ptr=np.r_[np.int64(0),sizes.cumsum()]
    data=np.fromiter(chain.from_iterable(values),dtype='int32',count=int(ptr[-1]))
    if data.size:assert data.min()>=0 and data.max()<30528
    else:data=np.zeros(1,np.int32)
    return ptr,data

class Blocks:
    def __init__(self,groups,docs,w):
        assert len(groups)>0 and len(docs)>0 and all(len(g)==5 for g in groups)
        self.qp,self.q=flatten([s for g in groups for s in g])
        self.dp,self.d=flatten(docs)
        self.w=np.ascontiguousarray(w,np.float32)
        assert self.w.shape==(30528,) and (self.w>=0).all() and np.isfinite(self.w).all()
        assert np.all(self.w[:104]==0)
        self.rows=len(groups)
        self.cols=len(docs)
        self.call=acquire()
    def make(self,qi,di,mode):
        assert mode in (0,1,2,3)
        ii,jj=[np.ascontiguousarray(t,dtype=np.int32) for t in (qi,di)]
        assert ii.shape==jj.shape and 0<len(ii)<=50000 and ii.ndim==1
        assert 0<=ii.min() and ii.max()<self.rows
        assert 0<=jj.min() and jj.max()<self.cols
        x=np.empty((len(ii),648),np.int32)
        lens=np.empty((len(ii),2),np.int32)
        args=[ii,jj,self.qp,self.q,self.dp,self.d,self.w,x,lens]
        assert all(a.flags.c_contiguous for a in args)
        self.call(len(ii),mode,*[a.ctypes.data for a in args])
        n=np.arange(len(ii))
        q=np.minimum(self.qp[ii*5+5]-self.qp[ii*5],378)+6
        d=np.minimum(self.dp[jj+1]-self.dp[jj],255)+1
        assert np.array_equal(lens[:,0],q) and np.array_equal(lens[:,1],d)
        assert np.all(x[:,0]==101) and np.all(x[n,q-1]==102) and np.all(x[n,q+d-1]==102)
        assert np.all(x[n,q+d]==0)
        return x,lens

def reference(group,doc,w,mode):
    def select(src,limit,context,pick):
        n=min(len(src),limit)
        k=n//24
        if not pick or n==len(src) or not k:return list(src[:n])
        prefix=n-12*k
        before=set(src[:prefix])
        parts=[src[j:j+12] for j in range(prefix,len(src),12)]
        scores=[sum(int(w[b])*(1 if b in before else 5) for b in set(v)&context) for v in parts]
        chosen=sorted(range(len(parts)),key=lambda i:-scores[i])[:k]
        included=set(range(prefix))
        for i in chosen:included.update(range(prefix+12*i,prefix+12*i+len(parts[i])))
        for i in range(prefix,len(src)):
            if len(included)==n:break
            included.add(i)
        return [src[i] for i in sorted(included)]
    d=select(doc,255,set(chain.from_iterable(group)),mode&1)
    quota=[0]*5
    left=378
    for i,j in enumerate(sorted(range(5),key=lambda k:min(510,len(group[k])))):
        quota[j]=min(len(group[j]),left//(5-i))
        left-=quota[j]
    result=[101]
    for seq,k in zip(group,quota):result+=select(seq,k,set(d),mode&2)+[102]
    result+=d+[102]
    return result+[0]*(648-len(result))

def test():
    rng=np.random.default_rng(10109)
    def tokens(n):return rng.integers(105,1005,size=int(n)).tolist()
    w=np.zeros(30528,np.float32)
    w[105:1005]=rng.integers(0,22,900)*5
    groups=[[[],[],[],[],[]],[[500]*58]*5,[[987]*440+[185,186],[],[],[],[]]]
    docs=[[],[202]*300,[560]*260+[185,186]]
    w[185]=w[186]=500
    for i in range(105):
        groups.append([tokens(n) for n in rng.choice([0,1,20,23,24,30,65,96,100,233,501,510,512,750,901],5)])
        docs.append(tokens(rng.choice([0,1,14,254,255,256,257,258,240,380,1300])))
    obj=Blocks(groups,docs,w)
    ix=np.r_[np.arange(len(groups)),rng.integers(0,len(groups),100)]
    iy=np.r_[np.arange(len(groups)),rng.integers(0,len(groups),100)]
    for mode in range(4):
        x,l=obj.make(ix,iy,mode)
        ref=np.array([reference(groups[i],docs[j],w,mode) for i,j in zip(ix,iy)])
        assert np.array_equal(x,ref)
        order=rng.permutation(len(ix))
        perm,L=obj.make(ix[order],iy[order],mode)
        assert np.array_equal(perm,x[order]) and np.array_equal(L,l[order])
        if mode==0:baseline=l
        assert np.array_equal(l,baseline)
        if mode==3:assert (x[2]==185).sum()==2
    print('synthetic block comparisons',4*len(ix),'OK including missing fields, repeated values, tails, ordering and lengths')

if __name__=='__main__':test()
