"""Exact in-memory recreation of one immutable training-fold feature cache."""
from safe import *
from feature import pair,props,get as sparse
import socket,subprocess

def rebuild():
    guard()
    q=sparse('single')
    fields=['doc','title','features','description','store']
    docs=[sparse(n) for n in fields]
    tr=meta('train');f=np.load(V1/'cache/folds.npy')
    k='fold3'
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

target=D/'fold3_evidence.npy'
src=target.with_suffix('.zst')
def restore():
    info=get(target.with_suffix('.meta.json'))
    v=rebuild()
    assert tuple(info['shape'])==v.shape and v.dtype==np.float32 and v.flags.c_contiguous
    h=hashlib.sha256(bytes.fromhex(info['header']))
    h.update(memoryview(v).cast('B'))
    assert h.hexdigest()==info['plain']
    return v
def compressed(v):
    a=np.ascontiguousarray(v.reshape(-1,v.shape[2]).T)
    blob=subprocess.run(['zstd','-q','-4','-c'],input=memoryview(a).cast('B'),stdout=subprocess.PIPE,check=True).stdout
    assert hashlib.sha256(blob).hexdigest()==get(target.with_suffix('.meta.json'))['compressed']
    return blob
def check_host():
    t=time.monotonic()
    host=socket.gethostname().split('.')[0]
    assert host in ('ai5','ai8')
    path=D/('rebuild_'+host+'.json')
    assert not path.exists()
    v=restore()
    raw=compressed(v)
    assert src.is_file() and src.read_bytes()==raw
    save(path,dict(host=host,script=sha(Path(__file__)),archive=sha(src),bytes=len(raw)))
    print('rebuilt original tensor and byte-identical compressed file',host,len(raw),round(time.monotonic()-t,1))

def release():
    guard()
    assert src.is_file() and not src.is_symlink() and src.stat().st_nlink==1 and not target.exists()
    for host in ('ai5','ai8'):
        check=get(D/('rebuild_'+host+'.json'))
        assert check['host']==host and check['script']==sha(Path(__file__)) and check['archive']==sha(src)
    import compact_cache
    assert hasattr(compact_cache,'REGENERATE_FOLD3')
    v=restore()
    assert src.read_bytes()==compressed(v)
    assert np.array_equal(compact_cache.arr(target),v)
    assert sha(src)==get(target.with_suffix('.meta.json'))['compressed']
    src.unlink()
    assert np.array_equal(compact_cache.arr(target),v)
    print('verified training fold 3 cache regeneration')
if __name__=='__main__':
    if sys.argv[1:]==['check']:check_host()
    elif sys.argv[1:]==['release']:release()
    elif sys.argv[1:]==['restore']:
        assert not src.exists()
        blob=compressed(restore())
        with src.open('xb') as h:h.write(blob)
        assert src.read_bytes()==blob
    else:raise ValueError('check, release or restore')
