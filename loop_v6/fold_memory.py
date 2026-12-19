"""Exact in-memory recreation of immutable development feature caches."""
from safe import *
from feature import pair,props,get as sparse
import socket,subprocess

def rebuild(k):
    guard()
    q=sparse('single')
    fields=['doc','title','features','description','store']
    docs=[sparse(n) for n in fields]
    tr=meta('train');f=np.load(V1/'cache/folds.npy')
    assert k in ('fold0','fold1','fold2')
    ids=meta('valid')['idx'] if k=='valid' else tr['idx'][f==int(k[-1])]
    p=stage()['cand'] if k=='valid' else np.load(V1/'cache'/f'{k}_cand.npy')
    check(p)
    a={};sv=[]
    def add(name,val):
        assert name not in a and np.isfinite(val).all() and val.shape==p.shape
        a[name]=val.astype('float32')
    start=time.monotonic()
    for name,doc in zip(fields,docs):
        z=np.stack([pair(q,doc,5*ids+i,p)[:,:,0] for i in range(5)])
        sv.append(z)
        # A review should contribute less when many candidates explain it equally well.
        mean=z.mean(-1,keepdims=True)
        normalized=(z-mean)/(z.std(-1,keepdims=True)+.018)
        rel=z/(.018+z.max(-1,keepdims=True))
        ordered=np.sort(normalized,axis=0)
        add(name+'_second',ordered[-2])
        add(name+'_top3',ordered[-3:].mean(0))
        add(name+'_trim',ordered[1:-1].mean(0))
        add(name+'_peers',np.log1p(4*rel).sum(0))
        add(name+'_two',np.sum(rel>.65,0))
        add(name+'_per_review',z.mean(0))
    z=np.stack(sv)
    mix=z[0]+.7*z[1]+.45*z[2]+.22*z[3]+.25*z[4]
    add('coherent',np.log1p(8*mix).mean(0))
    add('best_field',z.max(0).mean(0))
    add('multi_field',((z[1:]>0).sum(0)>1).sum(0))
    add('support',np.sort(mix,axis=0)[-3:].mean(0))
    # Token votes count distinct reviews. Do not learn any dictionary on evaluation labels.
    one=q.copy()
    one.data.fill(1)
    votes=sum(one[ids*5+i] for i in range(5)).tocsr()
    n=len(ids)
    for minimum in [2,3]:
        sel=votes.copy()
        sel.data[sel.data<minimum]=0;sel.eliminate_zeros()
        sel.data*=props[sel.indices,0]
        sel.sort_indices()
        for label,doc in zip(fields[:3],docs[:3]):
            z=pair(sel,doc,np.arange(n,dtype=np.int32),p)[:,:,0]
            add(label+'_repeat'+str(minimum),z)
    assert get(EXP/'evidence.json')['features']==list(a.keys())
    return np.stack(list(a.values()),axis=-1)

def stamp(p,h):
    return D/(p.stem+'_'+h+'_rebuilt.json')

def restore(p,audit=True):
    assert p in [D/f'fold{i}_evidence.npy' for i in range(3)]
    info=get(p.with_suffix('.meta.json'))
    if audit:
        for host in ('ai5','ai8'):
            obj=get(stamp(p,host))
            assert obj['host']==host and obj['code']==sha(Path(__file__))
            assert obj['archive']==info['compressed'] and obj['plain']==info['plain']
    value=rebuild(p.stem.split('_')[0])
    assert value.shape==tuple(info['shape']) and value.dtype==np.float32 and value.flags.c_contiguous
    h=hashlib.sha256(bytes.fromhex(info['header']))
    h.update(memoryview(value).cast('B'))
    assert h.hexdigest()==info['plain']
    return value

def pack(p,a):
    x=np.ascontiguousarray(a.reshape(-1,a.shape[2]).T)
    data=subprocess.run(['zstd','-q','-4','-c'],input=memoryview(x).cast('B'),stdout=subprocess.PIPE,check=True).stdout
    assert hashlib.sha256(data).hexdigest()==get(p.with_suffix('.meta.json'))['compressed']
    return data

def run(mode,k):
    guard()
    assert k in list('012') and mode in ('check','restore','release')
    host=socket.gethostname().split('.')[0]
    assert host in ('ai5','ai8')
    p=D/f'fold{k}_evidence.npy'
    archive=p.with_suffix('.zst')
    start=time.monotonic()
    a=restore(p,mode!='check')
    data=pack(p,a)
    if mode=='restore':
        with archive.open('xb') as f:f.write(data)
        assert archive.read_bytes()==data
    else:
        assert archive.is_file() and not archive.is_symlink() and archive.stat().st_nlink==1
        assert archive.read_bytes()==data and not p.exists()
        if mode=='check':
            assert not stamp(p,host).exists()
            save(stamp(p,host),dict(host=host,code=sha(Path(__file__)),archive=sha(archive),
               plain=get(p.with_suffix('.meta.json'))['plain']))
        else:
            import compact_cache
            assert getattr(compact_cache,'REBUILD_MEMORY',False)
            assert np.array_equal(compact_cache.arr(p),a)
            guard()
            assert sha(archive)==get(p.with_suffix('.meta.json'))['compressed']
            archive.unlink()
            assert np.array_equal(compact_cache.arr(p),a)
    print('verified',mode,k,host,len(data),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    for k in sys.argv[2:]:run(sys.argv[1],k)
