"""Reproducibility and matched mining checks on a single lab host."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['NCCL_ALGO']='Ring'
os.environ['NCCL_PROTO']='Simple'
from datetime import timedelta
from safe import *
from reverse_fit import network_state,state,checksum,schedule,torch,nn,fn,DDP,dist,contextlib,gpu,digest,loss
from reverse_eval import scatter,read
from evaluate import paired
from distractor_fit import predict
import local_hard
from reverse_groups import panel as makepanel
from distractor_pairs import build as original
from pilot_repeat import lossless
MODES=('closest',)+local_hard.MODES

def build(mode):
    assert mode in MODES
    if mode=='closest':return original(mode)
    return local_hard.build(mode)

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

def train(net,panel,order,rank,emit):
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

def strict():
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert not torch.is_deterministic_algorithms_warn_only_enabled()

def protocol(mode):
    assert mode in MODES
    spec=get(EXP/'local_hard.json')
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ('controlled_fit','local_hard','distractor_fit','distractor_pairs','reverse_fit','reverse_eval','screen_stack','pilot_repeat')},
        order=spec['order'],group=spec['configs'][mode]['group'],inputs=sha(EXP/'local_hard.json'),
        reference=sha(EXP/'querycross_swapped.json'),torch=str(torch.__version__),cuda=torch.version.cuda,
        config=[os.environ[k] for k in ('CUBLAS_WORKSPACE_CONFIG','NCCL_ALGO','NCCL_PROTO')])

def test():
    guard()
    strict()
    torch.set_num_threads(2)
    src=(ROOT/'distractor_fit.py').read_text()
    same=src[src.index('    m=DDP('):src.index('def sources():')]
    assert same in Path(__file__).read_text()
    sets,order,proof=local_hard.generate()
    assert proof==get(EXP/'local_hard.json')
    for mode in MODES:
        a=protocol(mode)
        assert digest(sets[mode])==a['group'] and digest(order)==a['order']
    assert a['order']==get(EXP/'querycross_swapped.json')['order']
    assert protocol('closest')['group']==get(EXP/'distractor_pairs.json')['configs']['closest']['group']
    print('verified train-only mining, optimizer and strict options',len(sets),len(order))

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key in ('controlled_'+mode,'repeated_'+mode)
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists() and not (D/(key+'.npy')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    strict()
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=22))
    t0=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-t0,1),*a,flush=True)
    proof=protocol(mode)
    net=network_state()
    initial=checksum(state(net))
    assert initial==get(EXP/'querycross_swapped.json')['start']
    net.cuda()
    panel,order=training_panel(mode,rank,emit)
    hist=train(net,panel,order,rank,emit)
    value=checksum(state(net))
    assert value!=initial and hist['updates']>=491
    emit('trained',hist['updates'])
    # For the reference, repeat from the same initial state, random seeds and frozen inputs.
    repeat=None
    if mode=='closest':
        del net
        torch.cuda.empty_cache()
        strict()
        net=network_state()
        assert checksum(state(net))==initial
        net.cuda()
        hist2=train(net,panel,order,rank,emit)
        repeat=dict(value=checksum(state(net)),training=hist2)
        repeat['identical']=repeat['value']==value and hist2==hist
        emit('second',repeat['identical'])
        if not repeat['identical']:
            # Only the second network is now in memory. Keep both training records.
            hist,repeat['training']=hist2,hist
            value,repeat['value']=repeat['value'],value
    del panel,order
    dist.barrier()
    full,stats=predict(net,rank,emit)
    buf=torch.empty((2000,200),dtype=torch.float32,device='cuda')
    if not rank:buf.copy_(torch.from_numpy(full))
    dist.broadcast(buf,0)
    if not rank:
        guard()
        report=dict(mode=mode,protocol=proof,n=16000,world=8,host=socket.gethostname().split('.')[0],
            start=initial,training=hist,value=value,tested=stats,repeat=repeat)
        assert proof==protocol(mode)
        save(dest,report)
        emit('standalone',stats['hits'])
    del net
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    guard()
    torch.cuda.empty_cache()
    # Match the already validated inference settings of the frozen attention branch.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic=False
    from screen_stack import setup
    record=get(dest)
    raw=buf.cpu().numpy()
    assert digest(raw)==record['tested']['scores']
    evaluate=setup()
    final,mix=evaluate(raw)
    final['parent_run']=sha(dest)
    if final['hits']>get(EXP/'trial_refit_cross_reverse.json')['hits']:
        path=D/(key+'.npy')
        persist(path,lossless(raw))
        assert digest(np.load(path).astype('f4'))==record['tested']['scores']
        final['cache']=sha(path)
    save(EXP/(key+'_stack.json'),final)
    print(key,'DONE',record['tested']['hits'],final['hits'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
