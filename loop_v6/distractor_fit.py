"""Matched single-epoch negative sampling ablations with in-memory evaluation."""
from safe import *
from reverse_fit import network_state,state,checksum,schedule,torch,nn,fn,DDP,dist,contextlib,gpu,digest,loss
from reverse_eval import scatter,read
from evaluate import paired
from distractor_pairs import build,MODES
import socket

def training_panel(mode,rank,emit):
    panel=torch.empty((16000,4,640),dtype=torch.int32,device='cuda')
    index=torch.empty((8000,2),dtype=torch.int32,device='cuda')
    if not rank:
        order,x=build(mode)
        index.copy_(torch.from_numpy(order))
        panel.copy_(torch.from_numpy(x))
        emit('prepared',len(order),len(x))
        del x
    dist.broadcast(index,0)
    dist.broadcast(panel,0)
    order=index.cpu().numpy()
    assert digest(order)==get(EXP/'querycross_swapped.json')['order']
    assert panel.eq(102).sum(-1).eq(6).all()
    return panel,gpu(schedule(order,rank))

def train(net,mode,rank,emit):
    panel,order=training_panel(mode,rank,emit)
    m=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
        dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    skip=0
    m.train()
    stats=torch.zeros(4,device='cuda')
    for j in range(500):
        if j%25==0:guard()
        frac=min((j+1)/50.,.1+.9*(499-j)/450.)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k in range(2):
            x=panel[order[j,k]].reshape(8,640).long()
            with m.no_sync() if k==0 else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    z=m(x,x!=0).reshape(2,4)
                obj,row,col=loss(z,False)
                scaler.scale(obj*.5).backward()
            stats+=torch.stack([obj.detach(),row,col,(z.detach().argmax(1)==0).float().mean()])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert skip<10 and torch.isfinite(stats).all()
        if j in (0,9) or (j+1)%100==0:
            data=stats.clone()
            dist.all_reduce(data)
            metrics=(data/(16*(j+1))).tolist()
            emit('train',j+1,metrics,skip)
    return dict(loss=metrics[0],row=metrics[1],reverse=None,
                training_top1=metrics[3],updates=500-skip,skips=skip)

def sources():
    return dict(source=sha(Path(__file__)),pairs=sha(EXP/'distractor_pairs.json'),
        common={k:sha(ROOT/(k+'.py')) for k in ['distractor_pairs','reverse_fit','reverse_eval','long_check','verify_upper']},
        original=sha(EXP/'querycross_swapped.json'))

def compare(z):
    ids=stage()['lam']
    y=meta('valid')['target']
    def top(s):return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
    result=top(z)
    stats={}
    for k in ('fixed','swapped','reverse'):
        b,report=read(k)
        assert report['hits']==r10(top(b),y)
        stats[k]=paired(result,top(b),y)
    return dict(n=len(y),hits=r10(result,y),scores=digest(z),comparisons=stats)

@torch.no_grad()
def predict(net,rank,emit):
    net.eval()
    ids=stage()['lam']
    order,own,shard,changes=scatter(ids,rank,False,emit)
    z=torch.full((len(shard),),float('nan'),device='cuda')
    prior=get(EXP/'queryeval_swapped.json')
    # Replay the reference on devices where hardware can differ, in the original batches.
    replay=socket.gethostname().split('.')[0]!=prior['host'] and rank==0
    if replay:
        import reverse_fit
        ref,_=reverse_fit.load('swapped')
        ref.cuda().eval()
        baseline,_=read('swapped')
        values=baseline.ravel()[order[rank::8]].copy()
        corrected=torch.full_like(z,float('nan'))
    with torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,width) in enumerate(own):
            if j%128==0:guard()
            if j%512==0:emit('predict',j,len(own))
            s=slice(off//8,off//8+n)
            x=shard[s,:width].contiguous().long()
            z[s]=net(x,x.ne(0))
            if replay:corrected[s]=ref(x,x.ne(0))
    assert torch.isfinite(z).all()
    gathered=[torch.empty_like(z) for _ in range(8)]
    dist.all_gather(gathered,z)
    if rank:return None,None
    full=np.empty(ids.shape,np.float32)
    full.ravel()[order]=torch.stack(gathered,1).cpu().numpy().ravel()
    assert np.isfinite(full).all()
    info=compare(full)
    if replay:
        revised=baseline.copy()
        assert np.isfinite(corrected.cpu().numpy()).all()
        revised.flat[order[rank::8]]=corrected.cpu().numpy()
        b=compare(revised)
        diff=np.abs(revised-baseline)
        assert np.count_nonzero(diff)<=len(shard)
        y=meta('valid')['target']
        def top(s):return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
        info['reference_device_check']=dict(hits=b['hits'],old=prior['hits'],count=int(np.count_nonzero(diff)),
            max_error=float(np.max(diff)),sample=len(shard),edge=paired(top(full),top(revised),y))
    return full,info

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='distractor_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    net=network_state()
    initial=checksum(state(net))
    assert initial==get(EXP/'querycross_swapped.json')['start']
    net.cuda()
    hist=train(net,mode,rank,emit)
    value=checksum(state(net))
    assert value!=initial and hist['updates']>=491
    emit('trained',hist['updates'])
    dist.barrier()
    full,stats=predict(net,rank,emit)
    if not rank:
        guard()
        report=dict(mode=mode,protocol=sources(),n=16000,world=8,host=socket.gethostname().split('.')[0],
            start=initial,training=hist,value=value,tested=stats,retained=False)
        # This is a standalone screening experiment. Never write per-example results by default.
        if (R/key/'retain').is_file():
            p=R/key/'state.pt'
            with p.open('xb') as f:torch.save(state(net),f)
            assert checksum(torch.load(p,map_location='cpu',weights_only=True))==value
            path=D/(key+'.npy')
            persist(path,full)
            assert np.array_equal(np.load(path),full)
            report.update(retained=True,sha=sha(p),logits=sha(path))
        save(dest,report)
        emit('DONE',stats['hits'],stats['comparisons']['swapped'])
    dist.barrier();dist.destroy_process_group()

def test():
    guard()
    for k in MODES:
        assert k in get(EXP/'distractor_pairs.json')['configs']
    base,_=read('swapped')
    a=compare(base)
    assert a['hits']==get(EXP/'queryeval_swapped.json')['hits'] and a['comparisons']['swapped']['lost']==0
    assert not a['comparisons']['swapped']['won']
    txt=(ROOT/'reverse_fit.py').read_text()
    ref=txt[txt.index('def train('):txt.index('def load(')]
    ref=ref.replace('input_panel(mode,rank,emit)','training_panel(mode,rank,emit)').replace("loss(z,mode=='reverse')","loss(z,False)").replace("reverse=metrics[2] if mode!='fixed' else None","reverse=None")
    assert ref in Path(__file__).read_text()
    print('training protocol and baseline scores PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
