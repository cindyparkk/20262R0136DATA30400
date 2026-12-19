"""Rebuild the four-layer CE predictions from base weights and a byte-exact delta."""
from safe import *
from ce_tax import torch,dist,CrossEncoder,inputs,tensor,pack,ranker,mining
from swap_extra import load
import ce_delta,io

def jobs(lens):
    assert len(lens)==400000 and (lens[:-1]>=lens[1:]).all()
    pieces=[]
    for r in range(8):
        i=r
        while i<len(lens):
            w=(int(lens[i])+7)//8*8
            n=min(128,8192//w,len(lens[i::8]))
            assert 1<=n and w<=640
            pieces.append((i,n,w))
            i+=8*n
    tally=np.zeros(len(lens),np.int32)
    for i,n,w in pieces:tally[i:i+8*n:8]+=1
    assert (tally==1).all()
    return sorted(pieces)

@torch.no_grad()
def main():
    guard()
    mode,key=sys.argv[1:]
    assert mode=='plain' and key=='verify_upper'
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
        diff=np.abs(rebuilt-raw)
        emit('comparison',int(np.count_nonzero(diff)),float(diff.max()))
        assert np.array_equal(raw,rebuilt)
        stats=ranker(rebuilt)[1]
        assert all(trial[k]==v for k,v in stats.items())
        assert trial['negatives']==mining('plain')[1]
        assert sig==get(EXP/'swap_plain.json')['ce1']
        save(out,dict(pairs=ids.size,alone=stats['alone'],score=sig,source=sha(Path(__file__)),
                 weight=trial['checkpoint'],world=world,max_diff=float(diff.max()),equal=True))
        emit('DONE',ids.size,stats['alone'])
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
