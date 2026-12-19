"""Run the three frozen scoring models on the official test split."""
from devices import *
import gc,importlib.util,io

def networks(n):
    import torch
    from small_ce import network
    from relation import Relation
    from safetensors.torch import load_file
    def build(net,key):
        raw={}
        for j in (1,2):
            p=BASE/'weights'/key/('model-%05d-of-00002.safetensors'%j)
            shard=load_file(str(p))
            assert not set(shard).intersection(raw)
            raw.update(shard)
        assert set(raw)==set(dict(net.named_parameters()))
        # The two fixed relation buffers are recomputed from the catalog and kernel definition.
        net.load_state_dict({**net.state_dict(),**raw},strict=True)
        return net.eval().requires_grad_(False)
    return [build(network()[0],'recover_rotation_repeat'),build(Relation(),'relation_valid'),
            build(Relation(),'recover_complement_valid')]

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def labels_free_quantize(a):
    a=a.astype('f2').astype('f4')
    lo=a.min(1,keepdims=True)
    scale=(a.max(1,keepdims=True)-lo)/255.
    code=np.rint((a-lo)/np.where(scale>0,scale,1.)).clip(0,255).astype('u1')
    return lo+scale*code

def compute(n,nets,docs,raw,pieces,ids,valid=False):
    from concurrent.futures import ThreadPoolExecutor
    tag='valid' if valid else 'official'
    t=time.monotonic()
    objects=n.blocks(pieces,docs)
    check(ids)
    assert len(ids)==len(pieces) and ids.shape[1]==200
    out=np.empty((*ids.shape,3),np.float32)
    world=len(nets)
    with ThreadPoolExecutor(world) as pool:
        for start in range(0,len(ids),1000):
            guard()
            stop=min(start+1000,len(ids))
            part=ids[start:stop]
            qi=np.repeat(np.arange(start,stop,dtype='i4'),200)
            di=part.ravel()
            tile=np.empty((len(di),3),'f4')
            for k in range(3):
                w=int(k!=0)
                lengths=((raw['clean' if w else 'select']!=0).sum(1)[qi]+
                    np.minimum(np.diff(objects[w].dp)[di],190 if w else 255)+1)
                order=np.argsort(-lengths,kind='stable')
                jobs=[(b,pool.submit(n.score_model,j,nets[j][k],raw,objects,qi[b],di[b],w))
                      for j,b in enumerate(order[j::world] for j in range(world))]
                for b,job in jobs:tile[b,k]=job.result()
            assert np.isfinite(tile).all()
            out[start:stop]=tile.reshape(len(part),200,3).astype('f2')
            log('scored',tag,stop,len(ids),round(time.monotonic()-t))
    assert np.isfinite(out).all()
    return out

def store_scores(path,z,cand):
    from complement_plan import encode,decode
    import zlib
    assert z.shape==(*cand.shape,3)
    blob=encode(z[:,:,2].copy())
    assert np.array_equal(decode(blob,len(z)),labels_free_quantize(z[:,:,2]))
    tmp=path.with_suffix('.part')
    with tmp.open('xb') as f:
        np.savez_compressed(f,ab=z[:,:,:2].astype('f2'),c=np.frombuffer(blob,'u1'),key=digest(cand))
        f.flush();os.fsync(f.fileno())
    assert not path.exists()
    tmp.rename(path)
    log('saved',path.name,path.stat().st_size)

def read_scores(path,cand):
    from complement_plan import decode
    with np.load(path,allow_pickle=False) as data:
        assert str(data['key'])==digest(cand)
        x=np.dstack([data['ab'].astype('f4'),decode(data['c'].tobytes(),len(cand))])
    assert x.shape==(*cand.shape,3) and np.isfinite(x).all()
    return x

def main():
    import copy
    part=int(sys.argv[1])
    assert part in [0,1]
    w=choose()
    from entry import prepare
    raw,pieces,test=prepare()
    import neural as n,torch
    assert torch.cuda.device_count()==w
    base=networks(n)
    ranks,vectors,cand,rr=n.retrieve(raw,w)
    docs=n.length_audit.catalog(n.wordpiece())
    models=[[copy.deepcopy(m).to('cuda:'+str(i)) for m in base] for i in range(w)]
    del base
    log('ready_for_scoring',digest(cand))
    for j in range(part,20,2):
        guard()
        path=HOME/f'part{j:02}.npz'
        sl=slice(j*1000,(j+1)*1000)
        if path.exists():
            read_scores(path,cand[sl]);continue
        x={k:raw[k][sl] for k in ('clean','select')}
        scores=compute(n,models,docs,x,pieces[sl],cand[sl])
        store_scores(path,scores,cand[sl])
        read_scores(path,cand[sl])
    log('COMPLETED',part)
if __name__=='__main__':
    try:main()
    except BaseException as e:error(e);sys.exit(1)
