"""Matched train-only query negatives for a warm-started cross-encoder."""
from safe import *
from small_ce import network,torch,nn,fn,dist,DDP,contextlib,gpu
from supervised_ce import initialize,ORIGIN
from span_delta import checksum
from nested import digest
import reverse_groups as rg
import span_groups
import socket

MODES=('fixed','swapped','reverse')

def dependencies():
    return dict(inputs=sha(EXP/'reverse_groups.json'),initial=sha(ORIGIN),
        code={n:sha(ROOT/(n+'.py')) for n in ('reverse_fit','reverse_groups','span_groups',
               'supervised_ce','small_ce','span_delta')})

def network_state():
    train=meta('train')
    torch.manual_seed(771)
    net,count=network()
    assert count==1585920
    src=initialize(net,train['idx'],train['target'])
    assert src==sha(ORIGIN)
    return net

def state(net):
    return {k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}

def loss(z,reverse):
    assert z.shape==(2,4)
    row=-fn.log_softmax(z,dim=1)[:,0].mean()
    # Query 1, column 1 scores the same product as query 0, column 0 and vice versa.
    col=fn.softplus(z.flip(0)[:,1]-z[:,0]).mean()
    return (.75*row+.25*col if reverse else row),row.detach(),col.detach()

def schedule(order,rank):
    return order.reshape(500,2,8,2)[:,:,rank,:].copy()

def input_panel(mode,rank,emit):
    panel=torch.empty((16000,4,640),dtype=torch.int32,device='cuda')
    index=torch.empty((8000,2),dtype=torch.int32,device='cuda')
    if not rank:
        order,g,stamp=rg.verified()
        if mode=='fixed':
            g=span_groups.groups(4)
            expected=get(EXP/'span_groups.json')['groups']['4']
        else:expected=stamp['preparation']['4']
        x,details=rg.panel(g)
        assert details['4']==expected
        if mode!='fixed':
            assert digest(x)==stamp['input']
            assert np.array_equal(g[order,0],g[order[:,::-1],1])
        index.copy_(torch.from_numpy(order))
        panel.copy_(torch.from_numpy(x))
        emit('ready',len(order),len(x))
        del x
    dist.broadcast(index,0)
    dist.broadcast(panel,0)
    order=index.cpu().numpy()
    assert digest(order)==get(EXP/'reverse_groups.json')['sampling']['order']
    return panel,gpu(schedule(order,rank))

def train(net,mode,rank,emit):
    panel,order=input_panel(mode,rank,emit)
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
                obj,row,col=loss(z,mode=='reverse')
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
    return dict(loss=metrics[0],row=metrics[1],reverse=metrics[2] if mode!='fixed' else None,
                training_top1=metrics[3],updates=500-skip,skips=skip)

def load(mode):
    assert mode in MODES
    key='querycross_'+mode
    rec=get(EXP/(key+'.json'))
    path=R/key/'state.pt'
    assert rec['mode']==mode and rec['dependencies']==dependencies()
    assert rec['parameters']==1585920 and rec['training']['updates']>=491
    assert rec['sha']==sha(path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert checksum(saved)==rec['value']
    model=network_state()
    assert checksum(state(model))==rec['start']
    with torch.no_grad():
        assert state(model).keys()==saved.keys()
        for name,p in model.named_parameters():
            if p.requires_grad:p.copy_(saved[name])
    assert checksum(state(model))==rec['value']
    return model,rec

def test():
    guard()
    torch.set_num_threads(2)
    order,g,stamp=rg.verified()
    byrank=np.stack([schedule(order,k) for k in range(8)],axis=2)
    assert np.array_equal(byrank.reshape(-1,2),order)
    assert np.array_equal(g[byrank,1],g[byrank[:,:,:,::-1],0])
    z=torch.randn(2,4,requires_grad=True)
    obj,row,rev=loss(z,True)
    ref=fn.cross_entropy(z,torch.zeros(2,dtype=torch.long))
    trans=fn.cross_entropy(torch.stack([z[0,:2],z[1,:2].flip(0)]).T,torch.arange(2))
    assert torch.allclose(obj,.75*ref+.25*trans)
    assert torch.allclose(obj,loss(z.flip(0),True)[0])
    assert torch.allclose(ref,loss(z,False)[0])
    obj.backward()
    assert torch.all(z.grad[:,0]<0) and torch.all(z.grad[:,1:]>0)
    net=network_state().eval()
    assert sum(v.numel() for v in state(net).values())==1585920
    print('matched order, crossed product identity, query loss gradient and checkpoint PASS',len(order))

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='querycross_'+mode
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    path=R/key/'state.pt'
    dest=EXP/(key+'.json')
    assert not path.exists() and not dest.exists()
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    net=network_state()
    initial=checksum(state(net))
    net.cuda()
    hist=train(net,mode,rank,emit)
    if not rank:
        guard()
        diff=state(net)
        assert checksum(diff)!=initial
        with path.open('xb') as f:torch.save(diff,f)
        origin=get(EXP/'reverse_groups.json')
        info=dict(mode=mode,dependencies=dependencies(),training=hist,start=initial,parameters=1585920,
                value=checksum(diff),sha=sha(path),n=16000,world=8,host=socket.gethostname().split('.')[0],
                order=origin['sampling']['order'],groups=origin['sampling']['initial' if mode=='fixed' else 'group'])
        save(dest,info)
        assert load(mode)[1]==info
        emit('DONE',hist['updates'],hist['row'])
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
