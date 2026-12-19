"""Keep the first shortlist and fusion fixed to measure CE hard-negative learning."""
from ce_train import *
from rankers import STORE as D,NEW,OUT
from evaluate import fused_order,paired,predict
def stage(k,which):
    prefix='' if which in ('old','new') else which+'_'
    return np.load(D/f'{prefix}{k}_stage.npz')
def report(k,which,ce):
    arr=stage(k,which)
    lam=arr['lam']
    cfg=read(E/'selected.json')
    assert cfg['weights']==[2,4,4] and cfg['epochs']['cascade']==2
    order=np.argsort(-ce,axis=1,kind='stable')
    pred=lam.copy();fused=lam.copy()
    pred[:,:50]=np.take_along_axis(lam[:,:50],order,axis=1)
    idx=fused_order(arr['pos'],order,cfg['weights'])
    fused[:,:50]=np.take_along_axis(lam[:,:50],idx,axis=1)
    check(fused);check(pred)
    y=split(k)['target'];old=predict(k,cfg)['fusion']
    np.save(D/f'{which}_{k}_fusion.npy',fused)
    result=dict(lambda_hits=hits(lam,y),ce_hits=hits(pred,y),fusion=hits(fused,y),v1=hits(old,y),vs_v1=paired(fused,old,y))
    if which=='new':
        ref=np.load(D/f'old_{k}_fusion.npy')
        result['vs_same_pool']=paired(fused,ref,y)
    write(OUT/f'{which}_{k}_cascade.json',result)
    print(which,k,result,flush=True)
@torch.no_grad()
def main():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    which=sys.argv[1]
    assert which in ('old','new','one','four')
    path=RUN/'ce/epoch2.pt' if which!='new' else NEW/'pairs/best.pt'
    meta=path.with_suffix('.json') if which!='new' else OUT/'pair_fit.json'
    assert sha(path)==read(meta)['sha']
    net=CrossEncoder()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net=net.eval().cuda();raw=dict(np.load(C/'input.npz'));data=device_data()
    for k in ('valid','test'):
        idx=split(k)['idx']
        rows=np.arange(len(idx))
        lam=stage(k,which)['lam'][:,:50]
        old=np.load(C/f'{k}_lambda.npy')[:,:50]
        eq=lam[:,:,None]==old[:,None,:]
        ce=np.take_along_axis(np.load(C/f'{k}2_cascade.npy'),eq.argmax(2),axis=1).astype('float32')
        i,j=np.where(~eq.any(2) if which!="new" else np.ones(lam.shape,bool))
        assert len(i)>0
        if not rank: print(k,'new pairs',len(i),flush=True)
        lens=raw['qlen'][idx[i]]+raw['dlen'][lam[i,j]]
        ix=np.argsort(-lens,kind='stable')
        piece=np.pad(ix,(0,(-len(ix))%world),mode='edge')[rank::world]
        q=torch.as_tensor(idx[i[piece]],device='cuda',dtype=torch.long)
        d=torch.as_tensor(lam[i[piece],j[piece]],device='cuda',dtype=torch.long)
        z=torch.empty(len(piece),device='cuda')
        pos=0
        with torch.autocast('cuda',dtype=torch.float16):
            while pos<len(piece):
                w=(int(lens[piece[pos]])+7)//8*8
                n=min(8192//w,len(piece)-pos,128)
                x,att=pack(data,q[pos:pos+n],d[pos:pos+n],width=w)
                z[pos:pos+n]=net(x,att)
                pos+=n
        out=[torch.empty_like(z) for _ in range(world)]
        dist.all_gather(out,z)
        if not rank:
            ce[i[ix],j[ix]]=torch.stack(out,dim=1).flatten()[:len(ix)].cpu().numpy()
            assert np.isfinite(ce).all()
            np.save(D/f'{which}_{k}_ce.npy',ce)
            report(k,which,ce)
        dist.barrier()
    dist.destroy_process_group()
    if not rank:print('DONE',flush=True)
if __name__=='__main__':main()
