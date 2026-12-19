"""Matched training for one, two or three in-category training targets as negatives."""
from safe import *
from reverse_fit import network_state,state,checksum,schedule,torch,nn,fn,DDP,dist,contextlib,gpu,digest,loss
from reverse_eval import scatter,read
from evaluate import paired
from quartet_groups import build,MODES,PAPER
from distractor_fit import predict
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


def protocol():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ('quartet_groups','quartet_fit','reverse_fit','distractor_fit','reverse_eval','screen_stack')},
      source=sha(EXP/'querycross_swapped.json'),inputs=sha(EXP/'quartet_groups.json'),paper=PAPER)

def test():
    guard()
    torch.set_num_threads(2)
    from quartet_groups import generate
    sets,order,a=generate()
    assert a==get(EXP/'quartet_groups.json') and digest(order)==get(EXP/'querycross_swapped.json')['order']
    reference=(ROOT/'distractor_fit.py').read_text()
    training=reference[reference.index('def training_panel('):reference.index('def sources(')]
    assert training in Path(__file__).read_text()
    original=(ROOT/'pressure_fit.py').read_text()
    assert original[original.index('def run():'):].replace('pressure_', 'quartet_') in Path(__file__).read_text()
    print('quartet_groups prepared and training, validation protocol matched',len(order))
def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='quartet_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    from datetime import timedelta
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=22))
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
    # Match the GPU generation used by the frozen attention model.
    buf=torch.empty((2000,200),dtype=torch.float32,device='cuda')
    if not rank:buf.copy_(torch.from_numpy(full))
    dist.broadcast(buf,0)
    if not rank:
        guard()
        report=dict(mode=mode,protocol=protocol(),n=16000,world=8,host=socket.gethostname().split('.')[0],
            start=initial,training=hist,value=value,tested=stats)
        save(dest,report)
        emit('standalone',stats['hits'])
    del net
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    guard()
    torch.cuda.empty_cache()
    from screen_stack import setup
    report=get(dest)
    raw=buf.cpu().numpy()
    assert digest(raw)==report['tested']['scores']
    score=setup()
    final,mix=score(raw)
    final['parent_run']=sha(dest)
    save(EXP/(key+'_stack.json'),final)
    print(key,'DONE',stats['hits'] if stats else report['tested']['hits'],final['hits'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
