"""Lossless float32 parameter deltas for the new upper-layer CE trials."""
from safe import *
from ce_delta import inputs,zstd,torch,ORIGIN

def checksum(x):
    h=hashlib.sha256()
    for k in sorted(x):
        a=x[k]
        assert a.device.type=='cpu' and a.dtype==torch.float32 and torch.isfinite(a).all()
        h.update(k.encode()+b'\x00')
        h.update(np.asarray(a.shape,dtype=np.int64).tobytes())
        h.update(a.numpy().tobytes())
    return h.hexdigest()

def compress(x,ref):
    parts=[]
    names=sorted(x)
    for k in names:
        assert ref[k].shape==x[k].shape and x[k].dtype==ref[k].dtype==torch.float32
        d=x[k].numpy().view(np.uint32)-ref[k].numpy().view(np.uint32)
        z=(d<<1)^((d.view(np.int32)>>31).view(np.uint32))
        parts.append(z.ravel().view(np.uint8).reshape(-1,4).T.tobytes())
    return zstd(json.dumps(names).encode()+b'\n'+b''.join(parts),'-5')

def restore(blob,ref):
    hdr,buf=zstd(blob,'-d').split(b'\n',1)
    names=json.loads(hdr)
    assert names==sorted(set(names)) and set(names)<=ref.keys()
    out={}
    off=0
    for k in names:
        u=ref[k]
        n=u.numel()*4
        v=np.frombuffer(buf,dtype=np.uint8,count=n,offset=off)
        z=v.reshape(4,-1).T.copy().view(np.uint32).reshape(u.shape)
        d=(z>>1)^(np.uint32(0)-(z&1))
        out[k]=torch.from_numpy((u.numpy().view(np.uint32)+d).view(np.float32))
        off+=n
    assert off==len(buf)
    return out

def store(path,x):
    guard()
    assert not path.exists() and not path.is_symlink()
    sig=checksum(x)
    base=inputs()
    blob=compress(x,base)
    a=restore(blob,base)
    assert checksum(a)==sig and all(torch.equal(a[k],v) for k,v in x.items())
    with path.open('xb') as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    assert checksum(restore(path.read_bytes(),base))==sig
    return dict(sha=sha(path),bytes=path.stat().st_size,tensors=len(x),full=sig)

def test():
    import io,ce_delta
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(913)
    r={str(j):torch.randn(3+j,87) for j in range(9)}
    r['0'][0,:4]=torch.tensor([0.,-0.,1.e-38,1.e38])
    v={k:-x.clone() for k,x in r.items()}
    assert checksum(v)==checksum(restore(compress(v,r),r))
    raw=torch.load(io.BytesIO(ce_delta.read()),map_location='cpu',weights_only=True)
    base=inputs()
    blob=compress(raw,base)
    assert checksum(restore(blob,base))==checksum(raw)
    print('span exact tensors PASS',len(raw),len(blob))
if __name__=='__main__':test()
