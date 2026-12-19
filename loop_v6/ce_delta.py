"""Exact archive of our plain control relative to its verified starting weights."""
from safe import *
import io,subprocess
import torch

PLAIN=R/'trial_ce_plain/update.pt'
OUT=PLAIN.with_suffix('.delta.zst')
ORIGIN=V1/'runs/ce/epoch2.pt'
def expected():
    return get(EXP/'trial_ce_plain.json')['checkpoint']
def inputs():
    assert get(EXP/'trial_ce_plain.json')['source']==get(ORIGIN.with_suffix('.json'))['sha']==sha(ORIGIN)
    return torch.load(ORIGIN,map_location='cpu',weights_only=True)
def zstd(buf,mode):
    return subprocess.run(['zstd','-q','-c',mode],check=True,input=buf,stdout=subprocess.PIPE).stdout
def build():
    assert sha(PLAIN)==expected() and PLAIN.stat().st_nlink==1 and not PLAIN.is_symlink()
    raw=PLAIN.read_bytes()
    ref=inputs()
    w=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    archive=np.frombuffer(raw,np.uint8).copy()
    segments=[]
    for key,t in w.items():
        if t.numel()<5000:continue
        u=ref[key]
        assert u.shape==t.shape and t.dtype==u.dtype==torch.float32
        block=t.numpy().tobytes()
        lo=raw.find(block[:512])
        hi=lo+len(block)
        assert lo>=0 and raw[lo:hi]==block
        assert all(lo>=end or hi<=start for start,end,_ in segments)
        segments.append((lo,hi,key))
        delta=t.numpy().view(np.uint32)-u.numpy().view(np.uint32)
        code=(delta<<1)^((delta.view(np.int32)>>31).view(np.uint32))
        archive[lo:hi]=code.ravel().view(np.uint8).reshape(-1,4).T.ravel()
    assert len(segments)==20
    header=json.dumps(segments,separators=(',',':')).encode()
    return zstd(header+b'\n'+archive.tobytes(),'-6')

def unpack(blob):
    ref=inputs()
    header,buf=zstd(blob,'-d').split(b'\n',1)
    data=np.frombuffer(buf,np.uint8).copy()
    for lo,hi,key in json.loads(header):
        code=data[lo:hi].reshape(4,-1).T.copy().view(np.uint32).ravel()
        delta=(code>>1)^(np.uint32(0)-(code&1))
        restored=ref[key].numpy().view(np.uint32).ravel()+delta
        data[lo:hi]=restored.view(np.uint8)
    result=data.tobytes()
    assert hashlib.sha256(result).hexdigest()==expected()
    return result

def read():
    if PLAIN.is_file():
        assert sha(PLAIN)==expected()
        return PLAIN.read_bytes()
    return unpack(OUT.read_bytes())

def verify():
    assert not OUT.is_symlink()
    rebuilt=unpack(OUT.read_bytes())
    if PLAIN.exists():assert PLAIN.read_bytes()==rebuilt
    state=torch.load(io.BytesIO(rebuilt),map_location='cpu',weights_only=True)
    assert state and all(torch.isfinite(v).all() for v in state.values())
    print('delta verified',len(rebuilt),OUT.stat().st_size,len(state),flush=True)

def pack():
    guard()
    assert not OUT.exists() and not OUT.is_symlink()
    blob=build()
    assert len(blob)<PLAIN.stat().st_size and unpack(blob)==PLAIN.read_bytes()
    print('byte comparison PASS',len(blob),flush=True)
    # The original remains in place during the entire write and both host checks.
    with OUT.open('xb') as f:
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        except OSError:
            if sha(PLAIN)==expected():OUT.unlink()
            raise
    assert OUT.read_bytes()==blob
    verify()

if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1:]==['pack']:pack()
    elif sys.argv[1:]==['verify']:verify()
    elif sys.argv[1:]==['restore']:
        raw=unpack(OUT.read_bytes())
        with PLAIN.open('xb') as f:f.write(raw)
        verify()
    elif sys.argv[1:]==['release']:
        guard()
        verify()
        import compact_ce
        assert compact_ce.plain().tobytes()==unpack(OUT.read_bytes())
        assert compact_ce.load_tax()
        assert PLAIN.stat().st_nlink==1 and not PLAIN.is_symlink() and sha(PLAIN)==expected()
        PLAIN.unlink()
        assert compact_ce.load_tax()
        verify()
    else:raise ValueError('pack, verify, release or restore')
