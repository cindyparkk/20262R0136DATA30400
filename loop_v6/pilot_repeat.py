"""Repeat a matched training screen on its original hardware and check the full stack."""
from safe import *
import socket
from reverse_fit import network_state,state,checksum,torch,dist,digest
from distractor_fit import predict,compare
import distractor_fit,pressure_fit,quartet_fit,subset_fit
from datetime import timedelta

FAMILIES={'distractor':distractor_fit,'pressure':pressure_fit,'quartet':quartet_fit,'subset':subset_fit}
def identity(task):
    family,mode=task.split('_')
    driver=FAMILIES[family]
    assert mode in driver.MODES
    ref=get(EXP/(task+'.json'))
    assert ref['mode']==mode and ref['world']==8 and ref['n']==16000
    assert ref['protocol']==(driver.sources() if family=='distractor' else driver.protocol())
    assert ref['start']==get(EXP/'querycross_swapped.json')['start']
    return driver,mode,ref

def lossless(z):
    assert z.shape==(2000,200) and z.dtype==np.float32 and np.isfinite(z).all()
    small=z.astype('f2')
    assert z.tobytes()==small.astype('f4').tobytes()
    return small

def validate(task):
    guard()
    driver,mode,ref=identity(task)
    key='recheck_'+task
    rec=get(EXP/(key+'.json'))
    assert rec['script']==sha(Path(__file__)) and rec['origin']==sha(EXP/(task+'.json'))
    assert rec['host']==ref['host'] and rec['start']==ref['start']
    path=D/(key+'.npy')
    assert sha(path)==rec['cache']
    raw=np.load(path,allow_pickle=False)
    assert raw.dtype==np.float16
    z=raw.astype('f4')
    assert digest(z)==rec['tested']['scores'] and np.array_equal(raw,lossless(z))
    assert {k:rec['tested'][k] for k in ('n','hits','scores','comparisons')}==compare(z)
    assert rec['equal']=={k:rec[k]==ref[k] for k in ('training','value','tested')}
    return z,rec

def run():
    guard()
    task,key=sys.argv[1:]
    assert key=='recheck_'+task and not (EXP/(key+'.json')).exists() and not (D/(key+'.npy')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    driver,mode,ref=identity(task)
    host=socket.gethostname().split('.')[0]
    assert host==ref['host']
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=22))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    net=network_state()
    initial=checksum(state(net))
    assert initial==ref['start']
    net.cuda()
    hist=driver.train(net,mode,rank,emit)
    value=checksum(state(net))
    assert value!=initial and hist['updates']>=491
    emit('trained',hist['updates'],value==ref['value'])
    dist.barrier()
    full,stats=predict(net,rank,emit)
    buf=torch.empty((2000,200),dtype=torch.float32,device='cuda')
    if not rank:buf.copy_(torch.from_numpy(full))
    dist.broadcast(buf,0)
    if not rank:
        guard()
        info=dict(host=host,mode=mode,training=hist,start=initial,value=value,tested=stats,
            origin=sha(EXP/(task+'.json')),script=sha(Path(__file__)))
        info['equal']={k:info[k]==ref[k] for k in ('training','value','tested')}
        path=D/(key+'.npy')
        data=lossless(full)
        persist(path,data)
        assert np.array_equal(np.load(path).astype('f4'),full)
        info.update(cache=sha(path))
        save(EXP/(key+'.json'),info)
        emit('standalone',stats['hits'],info['equal'])
    del net
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    guard()
    torch.cuda.empty_cache()
    from screen_stack import setup
    z,proof=validate(task)
    assert np.array_equal(buf.cpu().numpy(),z)
    evaluate=setup()
    rec,mix=evaluate(z)
    rec['parent_run']=sha(EXP/(key+'.json'))
    rec['matches_previous']=None
    previous=EXP/(task+'_stack.json')
    if previous.is_file():
        base=get(previous)
        rec['matches_previous']=all(rec[k]==v for k,v in base.items() if k!='parent_run')
        if proof['equal']['tested']:assert rec['matches_previous']
    dest=EXP/(key+'_stack.json')
    assert not dest.exists()
    save(dest,rec)
    print(key,'DONE',proof['tested']['hits'],rec['hits'],proof['equal'],flush=True)

def test():
    guard()
    torch.set_num_threads(2)
    for task in ('distractor_leaf','distractor_closest','pressure_gradient'):identity(task)
    from reverse_eval import read
    for mode in ('fixed','reverse','swapped'):
        x,info=read(mode)
        assert compare(x)['hits']==info['hits']
        assert lossless(x).nbytes==800000
    q=np.full((2000,200),0.1,dtype='f4')
    try:lossless(q)
    except AssertionError:pass
    else:raise AssertionError('inexact representation')
    print('matched training protocols, raw score round trip and rejection of lossy values PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
