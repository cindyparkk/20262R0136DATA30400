"""Reversible on-server compression of completed, validation-only scratch panels."""
from safe import *
from cold_scratch import packed,transform,regular
import subprocess,socket,io
ITEMS=('exchange_soft','exchange_mixed','exchange_clean','bag_valid','bank_views')
def expected(name):
    assert name in ITEMS
    return get(EXP/(name+'.json'))['cache' if name.startswith('exchange_') else 'sha']
def unpack(name,data):
    assert data[0]==2
    block=subprocess.run(['zstd','-qd','-c'],input=data[1:],check=True,stdout=subprocess.PIPE).stdout
    raw=transform(block,2,True)
    assert hashlib.sha256(raw).hexdigest()==expected(name)
    return raw
def fresh(p,raw):
    assert not p.exists() and not p.is_symlink() and p.parent.resolve()==D
    with p.open('xb') as f:
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        except OSError:
            regular(p)
            p.unlink()
            raise
    regular(p)
    assert p.read_bytes()==raw
def fetch(name):
    assert name in ITEMS
    p=D/(name+'.npy')
    blob=p.read_bytes() if p.exists() else unpack(name,p.with_suffix('.npy.shuffle.zst').read_bytes())
    assert hashlib.sha256(blob).hexdigest()==expected(name)
    return np.load(io.BytesIO(blob),allow_pickle=False)
def run(name,action):
    guard()
    assert name in ITEMS and action in ('prepare','confirm','pack','verify','restore')
    host=socket.gethostname().split('.')[0]
    p=D/(name+'.npy')
    q=p.with_suffix('.npy.shuffle.zst')
    stamp=q.with_suffix('.verified')
    if p.exists():
        regular(p)
        assert sha(p)==expected(name)
    if action=='prepare' and not q.exists():
        assert host=='ai5'
        raw=p.read_bytes()
        data=packed(name,raw)
        assert len(data)<len(raw) and unpack(name,data)==raw
        fresh(q,data)
    regular(q)
    raw=unpack(name,q.read_bytes())
    proof=(name+' '+expected(name)+' '+sha(q)+' ai8').encode()
    if action=='restore' and not p.exists():fresh(p,raw)
    if p.exists():
        assert raw==p.read_bytes() and sha(p)==expected(name)
        if action=='confirm':
            assert host=='ai8'
            if not stamp.exists():fresh(stamp,proof)
        if action=='pack':
            guard()
            regular(stamp)
            assert host=='ai5' and stamp.read_bytes()==proof
            assert packed(name,raw)==q.read_bytes() and unpack(name,q.read_bytes())==p.read_bytes()
            regular(p)
            p.unlink()
    if action!='prepare':
        regular(stamp)
        assert stamp.read_bytes()==proof
    a=fetch(name)
    assert a.dtype==np.float16 and a.size in (1200000,2400000) and np.isfinite(a).all()
    print(name,action,len(raw),q.stat().st_size,sha(q)[:12],p.exists(),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for name in sys.argv[2:]:run(name,sys.argv[1])
