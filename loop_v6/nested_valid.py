"""Validation runner using the same int32 training indices as the sampling proof."""
from nested_adapter import *
from nested_quartets import parts

def checked():
    fit,held,cand=parts('valid')
    ref=get(EXP/'nested_quartets.json')['splits']['valid']
    assert fit.dtype==np.int32 and np.array_equal(fit,np.arange(16000))
    assert np.array_equal(held,np.arange(16000,18000)) and np.array_equal(cand,stage()['lam'])
    assert all(ref[k]==digest(a) for k,a in [('fit',fit),('held',held),('candidates',cand)])
    return fit,cand

def run():
    guard()
    tag,key=sys.argv[1:]
    assert tag=='valid' and key=='nested_valid_run'
    key='nested_adapter_valid'
    dest=EXP/(key+'.json')
    path=D/(key+'.npy')
    assert not path.exists() and not dest.exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=25))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    if tag=='valid':
        from reverse_fit import network_state
        net=network_state().cuda()
        selected=ctx=None
        fit,cand=checked()
        snap=dict(origin=sha(EXP/'querycross_swapped.json'))
    strict()
    start=checksum(state(net))
    if tag=='valid':assert start==get(EXP/'querycross_swapped.json')['start']
    x,order,stamp=inputs(tag,fit,rank,selected,ctx,emit)
    hist=train(net,x,order,rank,emit)
    value=checksum(state(net))
    assert hist['updates']+hist['skips']==len(fit)//32 and start!=value
    del x,order
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    emit('encoding',cand.size)
    if tag=='valid':
        raw,metrics=predict(net,rank,emit)
        if not rank:snap['metrics']=metrics
    if not rank:
        guard()
        half=raw.astype('f2')
        assert np.isfinite(half).all() and half.astype('f4').tobytes()==raw.tobytes()
        persist(path,half)
        assert np.array_equal(half,np.load(path))
        proof=get(EXP/'nested_quartets.json')['splits'][tag]
        assert proof['candidates']==digest(cand) and proof['fit']==digest(fit)
        info=dict(launcher=sha(Path(__file__)),tag=tag,n=len(cand),pairs=cand.size,split=proof,source=source(),start=start,value=value,
            adapt=hist,inputs=stamp,host=socket.gethostname().split('.')[0],sha=sha(path),scores=digest(raw),**snap)
        save(dest,info)
        assert saved(tag)[1]==info
        emit('DONE',info['metrics']['hits'])
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    if sys.argv[1:]==['test']:
        guard()
        f,c=checked()
        print('indices verified',f.dtype,len(f),c.shape)
    else:run()
