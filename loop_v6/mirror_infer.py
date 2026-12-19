"""Reverse the five complete review spans and pool the two CE logits at equal weight."""
from safe import *
from ce_tax import torch,dist,CrossEncoder,inputs,tensor,pack,ranker,mining
from swap_extra import load
import ce_delta,io
from evaluate import paired
from verify_upper import jobs
from review_order import mirror
def check_dependencies():
    c=get(EXP/'review_order.json')
    assert c['code']==sha(ROOT/'review_order.py') and c['checks']==120 and c['n']==16000
    v=get(EXP/'verify_upper.json')
    assert v['source']==sha(ROOT/'verify_upper.py') and v['equal'] and v['max_diff']==0.
    assert v['weight']==get(EXP/'trial_ce_plain.json')['checkpoint']
    return v

def calculate(ids,y,raw,back):
    mean=(raw+back)*.5
    def sort(s):
        return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],axis=1)
    standard,flip,pooled=map(sort,(raw,back,mean))
    base=r10(standard,y)
    overlap=(standard[:,:,None]==flip[:,None,:]).any(2).sum(1)
    assert np.array_equal(mean,(back+raw)*.5)
    return mean,dict(original=base,hits=r10(pooled,y),reverse=r10(flip,y),vs_control=paired(pooled,standard,y),
                     vs_reverse=paired(pooled,flip,y),reversed_control=paired(flip,standard,y),
                     common=int(overlap.sum()),stable=int((overlap==10).sum()))

def logits():
    ref=check_dependencies()
    p=D/'long_mirror.npy'
    r=get(EXP/'long_mirror.json')
    assert r['source']==sha(Path(__file__)) and r['score']==sha(p)
    assert r['preprocess']==get(EXP/'review_order.json') and r['validation']==sha(EXP/'verify_upper.json')
    ids=stage()['lam']
    raw,sig=load('plain',ids)
    assert ref['score']==sig==r['reference'] and ref['weight']==r['weight']
    mean,results=calculate(ids,meta('valid')['target'],raw,np.load(p).astype('float32'))
    assert all(r[k]==v for k,v in results.items())
    return mean,r['score']

@torch.no_grad()
def main():
    guard()
    mode,key=sys.argv[1:]
    assert mode=='plain' and key=='long_mirror'
    verified=check_dependencies()
    cache=D/(key+'.npy')
    assert not cache.exists()
    out=EXP/(key+'.json')
    assert not out.exists()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    assert torch.cuda.get_device_name(rank)=='NVIDIA GeForce RTX 2080 Ti'
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*s):
        if not rank:print(key,round(time.monotonic()-start,1),*s,flush=True)
    trial=get(EXP/'trial_ce_plain.json')
    assert trial['world']==8 and trial['script']==sha(ROOT/'ce_tax.py')
    src=V1/'runs/ce/epoch2.pt'
    assert sha(src)==trial['source']
    net=CrossEncoder()
    net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True),strict=True)
    update=ce_delta.read()
    assert hashlib.sha256(update).hexdigest()==trial['checkpoint']
    changed=torch.load(io.BytesIO(update),map_location='cpu',weights_only=True)
    net.model.requires_grad_(False)
    for layer in net.model.encoder.layers[-4:]:layer.requires_grad_(True)
    tr={k:v for k,v in net.named_parameters() if v.requires_grad}
    assert changed.keys()==tr.keys()
    for k,v in tr.items():v.copy_(changed[k])
    del changed,update
    net.cuda().eval()
    batch=inputs('valid')
    original=batch[0].cpu().numpy()
    x_mirror=mirror(original)
    assert np.array_equal(mirror(x_mirror),original)
    batch=(tensor(x_mirror),*batch[1:])
    ids=stage()['lam']
    lens=(batch[1].cpu().numpy()[:,None]+batch[3].cpu().numpy()[ids]).ravel()
    order=np.argsort(-lens,kind='stable')
    sched=jobs(lens[order])[rank::world]
    q,d=tensor(order//200),tensor(ids.ravel()[order])
    z=torch.zeros((len(order),2),device='cuda')
    emit('ready',len(sched),len(tr))
    with torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,w) in enumerate(sched):
            if j%128==0:
                guard()
                if j%512==0:emit('predict',j,len(sched))
            idx=slice(off,off+8*n,8)
            x,m=pack(batch,q[idx],d[idx],w)
            z[idx,0]=net(x,m)
            z[idx,1]=1
    dist.reduce(z,0)
    if not rank:
        block=z.cpu().numpy()
        assert (block[:,1]==1).all() and np.isfinite(block).all()
        rebuilt=np.empty(ids.shape,dtype=np.float32)
        rebuilt.ravel()[order]=block[:,0]
        raw,sig=load('plain',ids)
        assert sig==verified['score'] and np.isfinite(rebuilt).all()
        assert np.array_equal(rebuilt,rebuilt.astype('float16'))
        unchanged=(original==x_mirror).all(1)
        assert np.array_equal(raw[unchanged],rebuilt[unchanged])
        y=meta('valid')['target']
        assert not np.intersect1d(y,meta('train')['target']).size
        mean,stats=calculate(ids,y,raw,rebuilt)
        assert stats['original']==verified['alone']
        persist(cache,rebuilt.astype('float16'))
        assert np.array_equal(np.load(cache),rebuilt)
        save(out,dict(**stats,n=len(y),pairs=ids.size,world=world,score=sha(cache),source=sha(Path(__file__)),
                mapping=sha(ROOT/'verify_upper.py'),preprocess=get(EXP/'review_order.json'),
                validation=sha(EXP/'verify_upper.json'),reference=sig,weight=verified['weight']))
        emit('DONE',stats['original'],stats['reverse'],stats['hits'],stats['common'])
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
