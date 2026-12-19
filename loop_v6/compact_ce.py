"""Store this run's two CE controls in lossless form; retain the plain reference."""
from safe import *
import io,subprocess
reference=R/'trial_ce_plain/update.pt'
target=R/'trial_ce_tax/update.pt'
packed=target.with_suffix('.xor.zst')
def digest(p):return get(EXP/(p.parent.name+'.json'))['checkpoint']
def plain():
    if not reference.is_file():
        from ce_delta import read
        return np.frombuffer(read(),np.uint8)
    assert not reference.is_symlink() and sha(reference)==digest(reference)
    return np.frombuffer(reference.read_bytes(),np.uint8)
def restore_bytes():
    raw=subprocess.run(['zstd','-qdc',str(packed)],check=True,stdout=subprocess.PIPE).stdout
    v=np.frombuffer(raw,np.uint8)
    n=len(v)//4*4
    result=(plain()^np.r_[v[:n].reshape(4,-1).T.ravel(),v[n:]]).tobytes()
    assert hashlib.sha256(result).hexdigest()==digest(target)
    return result
def load_tax():
    import torch
    return torch.load(io.BytesIO(restore_bytes()),map_location='cpu',weights_only=True)
def pack():
    guard()
    assert not target.is_symlink() and target.stat().st_nlink==1
    assert sha(target)==digest(target) and not packed.exists()
    src=target.read_bytes()
    delta=plain()^np.frombuffer(src,np.uint8)
    n=len(delta)//4*4
    v=np.r_[delta[:n].reshape(-1,4).T.ravel(),delta[n:]]
    out=subprocess.run(['zstd','-q','-5','-c'],input=v.tobytes(),check=True,stdout=subprocess.PIPE).stdout
    assert len(out)<len(src)
    print('lengths',len(src),len(out),flush=True)
    with packed.open('xb') as f:
        try:
            f.write(out);f.flush();os.fsync(f.fileno())
        except OSError:
            if sha(target)==digest(target):packed.unlink()
            raise
    assert restore_bytes()==src and len(load_tax()) and sha(target)==digest(target)
    target.unlink()
    print('byte verified, saved',len(src)-len(out))
if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack()
    elif sys.argv[1:]==['verify']:print('loaded',len(load_tax()))
    elif sys.argv[1:]==['restore']:
        src=restore_bytes()
        with target.open('xb') as f:f.write(src)
        assert sha(target)==digest(target)
    else:raise ValueError('pack, verify or restore')
