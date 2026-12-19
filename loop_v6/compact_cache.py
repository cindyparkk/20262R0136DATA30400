"""Lossless compression for this loop's own recomputable feature arrays.
Only remove an old scratch array after reconstructing and checking every byte.
"""
from safe import *
import subprocess,io
NAMES=['fold%d_evidence'%i for i in range(4)]+['valid_evidence','valid_base']
REGENERATE_FOLD3=True
REBUILD_MEMORY=True
REBUILD_VALID=True
def arr(p):
    if p.exists():return np.load(p,mmap_mode='r')
    assert p.parent==D and p.stem in NAMES
    return decompress(p)
def decompress(p):
    src=p.with_suffix('.zst')
    if not src.exists() and p==D/'valid_base.npy':return rebuild_valid_base()
    if REBUILD_VALID and not src.exists() and p==D/"valid_evidence.npy":
        import valid_memory
        return valid_memory.restore(p)
    if REBUILD_MEMORY and not src.exists() and p in [D/f"fold{i}_evidence.npy" for i in range(3)]:
        import fold_memory
        return fold_memory.restore(p)
    if REGENERATE_FOLD3 and not src.exists() and p==D/'fold3_evidence.npy':
        import fold_rebuild
        for host in ('ai5','ai8'):
            info=get(D/('rebuild_'+host+'.json'))
            assert info['host']==host and info['script']==sha(Path(fold_rebuild.__file__))
        return fold_rebuild.restore()
    info=get(p.with_suffix('.meta.json'))
    assert sha(src)==info['compressed']
    blob=subprocess.run(['zstd','-qdc',str(src)],check=True,stdout=subprocess.PIPE).stdout
    block=np.frombuffer(blob,dtype='float32').reshape(info['shape'][2],-1)
    value=np.ascontiguousarray(block.T).reshape(info['shape'])
    h=hashlib.sha256(bytes.fromhex(info['header']))
    h.update(memoryview(value).cast('B'))
    assert h.hexdigest()==info['plain']
    return value
from functools import lru_cache
@lru_cache(maxsize=1)
def rebuild_valid_base():
    guard()
    import base_memory
    path=D/'valid_base.npy'
    v=base_memory.features('valid')
    info=get(path.with_suffix('.meta.json'))
    assert v.dtype==np.float32 and v.flags.c_contiguous and tuple(info['shape'])==v.shape
    h=hashlib.sha256(bytes.fromhex(info['header']))
    h.update(memoryview(v).cast('B'))
    assert h.hexdigest()==info['plain']
    v.flags.writeable=False
    return v
def compact(p):
    guard()
    assert p.parent==D and p.stem in NAMES and p.is_file() and not p.is_symlink()
    a=np.load(p,mmap_mode='r')
    assert a.dtype==np.float32 and a.ndim==3 and a.flags.c_contiguous
    src=p.with_suffix('.zst')
    assert not src.exists() and not p.with_suffix('.meta.json').exists()
    with p.open('rb') as f:header=f.read(a.offset)
    raw=np.ascontiguousarray(a.reshape(-1,a.shape[2]).T)
    tmp=p.with_suffix('.part.zst')
    assert not tmp.exists()
    with tmp.open('xb') as f:
        subprocess.run(['zstd','-q','-4','-c'],input=memoryview(raw).cast('B'),stdout=f,check=True)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,src)
    info=dict(shape=a.shape,header=header.hex(),compressed=sha(src),plain=sha(p))
    save(p.with_suffix('.meta.json'),info)
    other=decompress(p)
    assert np.array_equal(a,other) and sha(p)==info['plain'] and src.stat().st_size<p.stat().st_size
    diff=p.stat().st_size-src.stat().st_size
    del a,other,raw
    p.unlink()
    return diff
if __name__=='__main__':
    if sys.argv[1:]==['compress']:
        total=0
        for name in NAMES:
            p=D/(name+'.npy')
            if p.exists():total+=compact(p)
            else:decompress(p)
            print(name,'verified; bytes saved',total,flush=True)
    elif sys.argv[1:]==['verify']:
        for name in NAMES:arr(D/(name+'.npy'))
        print('verified')
    else:raise ValueError('compress or verify')
