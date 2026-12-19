"""Reversible byte-shuffle + Zstandard for inactive, reproducible offline feature caches."""
from safe import *
import subprocess,io
ITEMS=('mlm_q_mass','mlm_q_info','mlm_q_idx','mlm_doc_info','mlm_doc_mass','mlm_doc_idx')
def expected(name):
    assert name in ITEMS
    _,side,k=name.split('_')
    cfg=get(EXP/'mlm_expand.json')
    assert cfg['script']==sha(ROOT/'mlm_fields.py')
    return cfg['data'][side]['hashes'][('idx','mass','info').index(k)]
def transform(raw,w,reverse):
    assert len(raw)%w==0
    a=np.frombuffer(raw,'u1')
    return a.reshape(w,-1).T.tobytes() if reverse else a.reshape(-1,w).T.tobytes()
def packed(name,data):
    w=np.load(io.BytesIO(data),allow_pickle=False).dtype.itemsize
    assert w in (1,2)
    return bytes([w])+subprocess.run(['zstd','-q','-6','-c'],input=transform(data,w,False),check=True,stdout=subprocess.PIPE).stdout
def unpack(name,data):
    w=data[0]
    assert w in (1,2)
    raw=transform(subprocess.run(['zstd','-qd','-c'],input=data[1:],check=True,stdout=subprocess.PIPE).stdout,w,True)
    assert hashlib.sha256(raw).hexdigest()==expected(name)
    return raw
def regular(p):
    assert p.is_file() and p.resolve()==p and not p.is_symlink()
    assert p.stat().st_uid==os.getuid() and p.stat().st_nlink==1
def create(p,data):
    assert not p.exists() and not p.is_symlink()
    with p.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    regular(p)
    assert p.read_bytes()==data
def run(name,action):
    guard()
    assert name in ITEMS and action in ('pack','verify','restore')
    p=D/(name+'.npy')
    q=p.with_suffix('.npy.shuffle.zst')
    orig=expected(name)
    if p.exists():regular(p);assert sha(p)==orig
    if action=='pack' and not q.exists():
        raw=p.read_bytes()
        data=packed(name,raw)
        assert len(data)<len(raw) and unpack(name,data)==raw
        create(q,data)
    regular(q)
    raw=unpack(name,q.read_bytes())
    if action=='restore' and not p.exists():create(p,raw)
    if p.exists():
        assert raw==p.read_bytes() and sha(p)==orig
        if action=='pack':
            guard()
            assert packed(name,raw)==q.read_bytes()
            assert unpack(name,q.read_bytes())==p.read_bytes()
            regular(p);p.unlink()
    print(name,action,len(raw),q.stat().st_size,'verified',flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for name in sys.argv[2:]:run(name,sys.argv[1])
