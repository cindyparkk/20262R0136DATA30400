"""Only evaluate new pairs. Reuse saved v1 scores for exactly matching pairs."""
from ce_train import *
from cascade import D,report
@torch.no_grad()
def main():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    path=RUN/'ce/epoch2.pt'
    assert sha(path)==read(path.with_suffix('.json'))['sha']
    net=CrossEncoder()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net=net.eval().cuda();raw=dict(np.load(C/'input.npz'));data=device_data()
    for k in sys.argv[1:]:
        idx=split(k)['idx']
        rows=np.arange(len(idx))
        lam=np.load(D/f'{k}_stage.npz')['lam'][:,:50]
        old=np.load(C/f'{k}_lambda.npy')[:,:50]
        eq=lam[:,:,None]==old[:,None,:]
        ce=np.take_along_axis(np.load(C/f'{k}2_cascade.npy'),eq.argmax(2),axis=1).astype('float32')
        i,j=np.where(~eq.any(2))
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
            np.save(D/f'{k}_ce.npy',ce)
            report(k,ce)
        dist.barrier()
    dist.destroy_process_group()
    if not rank:print('DONE',flush=True)
if __name__=='__main__':main()
