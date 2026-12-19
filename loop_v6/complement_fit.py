"""Produce held-out supplemental CE scores for training a new ranker."""
from controlled_fit import *
from relation import Relation,device_data,tune
from complement_plan import plan,training_only,restrict,TAGS,save_scores,stats
from second_fit import features,prepare,tokens,unpack,objective,WIDTHS,model,reference
from window_fold import dataset,partition,build
from window_audit import source
from wide_groups import groups
import second_fit,fixed_batches,gc,inspect
KEY='complement'

def provenance():
    return dict(script=sha(Path(__file__)),base=sha(EXP/'second_four.json'),
        sources={k:sha(ROOT/(k+'.py')) for k in ('complement_plan','nested_quartets','second_fit',
                   'relation','window_fold','window_audit','window_panel','mlm_fields','trial_relation',
                   'fixed_batches','nested','view_dual','controlled_fit','wide_groups','window_fit')},
        preprocessing=source(),groups=sha(EXP/'nested_quartets.json'))

def build_train(tag,fit,g,order,rank,emit):
    n=len(fit)
    assert n in (12000,16000) and g.shape==(n,4) and order.shape==(n//2,2)
    t=meta('train')
    assert np.array_equal(g[:,0],t['target'][fit])
    x=torch.empty((n,4,577),device='cuda',dtype=torch.int32)
    ix=torch.empty((n//2,2),device='cuda',dtype=torch.int32)
    sig={}
    if not rank:
        ctx,_=prepare(t['idx'][fit])
        d,q=tokens()
        a,changed=features(ctx,q[fit],d,g)
        sig=dict(all=digest(a),four=digest(a),changed=changed,order=digest(order),group=digest(g))
        ix.copy_(torch.from_numpy(order))
        x.copy_(torch.from_numpy(a))
        emit('ready',len(g),changed)
    dist.broadcast(ix,0)
    dist.broadcast(x,0)
    assert digest(ix.cpu().numpy())==digest(order)
    return x,ix.reshape(n//32,2,8,2)[:,:,rank,:].reshape(n//32,4).long(),sig

def train(net,mode,panel,order,rank,emit):
    n=WIDTHS[mode]
    count=len(panel)
    steps=count//32
    assert count in (12000,16000) and mode=='four'
    assert panel.shape==(count,n,577) and order.shape==(steps,4)
    batch=2 if n==4 else 1
    split=4//batch
    model=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
           dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    stats=torch.zeros(2,device='cuda')
    skips=0
    model.train()
    for j in range(steps):
        if j%25==0:guard()
        frac=min((j+1)/(.1*steps),.1+.9*(steps-1-j)/(.9*steps))
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k,idx in enumerate(order[j].split(batch)):
            sample=unpack(panel[idx].reshape(batch*n,577))
            with model.no_sync() if k+1<split else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    raw=model(*sample)
                obj,acc=objective(raw,n)
                scaler.scale(obj/split).backward()
            stats+=torch.stack([obj.detach(),acc])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skips+=int(scaler.get_scale()<before)
        if j in (0,9) or (j+1)%100==0 or j+1==steps:
            tmp=stats.clone()
            dist.all_reduce(tmp)
            assert skips<10 and torch.isfinite(tmp).all()
            metrics=(tmp/(8*split*(j+1))).tolist()
            emit('train',j+1,metrics,skips,torch.cuda.max_memory_allocated()//2**20)
    opt.zero_grad(set_to_none=True)
    return dict(updates=steps-skips,skips=skips,loss=metrics[0],training_top1=metrics[1],width=n)


def audit_train():
    # Check that for a 16,000-query fit only the row-count notation changes.
    a=inspect.getsource(train)
    a=a.replace("    count=len(panel)\n    steps=count//32\n    assert count in (12000,16000) and mode=='four'\n","")
    a=a.replace('(count,n,577)','(16000,n,577)').replace('(steps,4)','(500,4)')
    a=a.replace('in range(steps)','in range(500)').replace('(j+1)/(.1*steps),.1+.9*(steps-1-j)/(.9*steps)','(j+1)/50.,.1+.9*(499-j)/450.')
    a=a.replace('(j+1)%100==0 or j+1==steps:', '(j+1)%100==0:').replace('updates=steps-skips','updates=500-skips')
    assert a==inspect.getsource(second_fit.train)
    assert get(EXP/'second_four.json')['protocol']==second_fit.provenance()

def test():
    guard()
    training_only()
    restrict()
    torch.set_num_threads(2)
    audit_train()
    fit,held,ids,g,order,proof=plan('0')
    idx,gold,q,rows,pool,_,_=dataset('0')
    assert np.array_equal(gold,g[:,0]) and np.array_equal(ids,pool) and np.array_equal(held,rows)
    d,qs=tokens()
    ctx,_=prepare(idx)
    a,changed=features(ctx,qs[fit],d,g[:256])
    assert a.shape==(256,4,577)
    assert all(np.array_equal(a[i:i+32,0,0],qs[fit[i:i+32],0]) for i in range(0,256,32))
    assert np.array_equal(qs[held],partition(held,ids)[1])
    print(KEY,'nested inputs, train source, held query mapping and prefix PASS',len(fit),changed,flush=True)

@torch.no_grad()
def heldout(net,tag,q,held,ids,rank,emit):
    guard()
    docs,qs,order,local,di,length,jobs=partition(held,ids)
    part=torch.empty((ids.size,577),device='cuda',dtype=torch.int32)
    if not rank:
        ctx,_=prepare(q)
        panel,ix,l,changed=build(ctx,qs,docs,ids,8,True,2)
        assert np.array_equal(order,ix) and np.array_equal(length,l)
        assert int(changed.sum())==get(EXP/('window_fold_'+tag+'.json'))['changed']
        part.copy_(torch.from_numpy(panel))
        emit('inference',int(changed.sum()))
        del panel,ctx
    dist.broadcast(part,0)
    def make(ix,w):
        x=part[ix,:w].contiguous().long()
        return x,x.ne(0),part[ix,576:].contiguous().long()
    result=fixed_batches.run(net,length,rank,8,make,emit)
    if not rank:
        raw=np.empty(ids.shape,np.float32)
        raw.ravel()[order]=result[:,0]
        assert np.isfinite(raw).all()
        return raw

def run():
    guard()
    training_only()
    restrict()
    audit_train()
    tag,key=sys.argv[1:]
    assert tag in TAGS and key==KEY+'_'+tag
    assert not (EXP/(key+'.json')).exists() and not (D/(key+'.bin.zst')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8 and socket.gethostname().split('.')[0]=='ai5'
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=25))
    start=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-start,1),*a,flush=True)
    fit,held,ids,g,order,proof=plan(tag)
    p=get(EXP/'second_four.json')
    prior={}
    if tag=='valid':
        net=model().cuda()
    else:
        idx,gold,q,rows,pool,original,base=dataset(tag)
        assert np.array_equal(gold,g[:,0]) and np.array_equal(ids,pool) and np.array_equal(held,rows)
        torch.manual_seed(771)
        net=Relation().cuda()
        emit('ready',len(idx),len(q))
        data=device_data()
        history,neg=tune(net,data,idx,gold,rank,8,emit,tag)
        assert neg==base['negative_sha']
        prior=dict(history=history,negatives=neg,base=sha(EXP/('relation_'+tag+'.json')))
        del data
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    strict()
    origin=checksum(state(net)) if not rank else None
    x,index,stamp=build_train(tag,fit,g,order,rank,emit)
    if not rank:
        assert stamp['order']==proof['order'] and stamp['group']==proof['group']
        if tag=='valid':assert stamp==p['inputs'] and origin==p['start']
    hist=train(net,'four',x,index,rank,emit)
    del x,index
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    result=checksum(state(net)) if not rank else None
    if not rank:
        assert origin!=result
        if tag=='valid':assert result==p['value'] and hist==p['training']
    emit('trained',hist['updates'])
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic=False
    if tag=='valid':
        z,metrics=second_fit.infer(net,rank,emit)
        if not rank:assert metrics==p['tested']
    else:z=heldout(net,tag,q,held,ids,rank,emit)
    if not rank:
        if tag=='valid':
            ref=reference()
            y=meta('valid')['target']
        else:
            path=D/f'window_fold_{tag}.npy'
            assert sha(path)==get(EXP/f'window_fold_{tag}.json')['sha']
            ref=np.load(path).astype('f4')
            y=meta('train')['target'][held]
        rec=stats(z,ids,y,ref)
        info=dict(tag=tag,source=provenance(),train=len(fit),split=proof,inputs=stamp,prior=prior,
                  start=origin,value=result,training=hist,tested=rec)
        save_scores(tag,z,info)
        emit('DONE',rec['baseline'],rec['hits'],rec['compressed'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
