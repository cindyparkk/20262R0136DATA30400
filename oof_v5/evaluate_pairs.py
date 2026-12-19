"""Score all 2,000 x 50 fixed pairs in each split. Only expose validation metrics here."""
from ce_train import *
from common5 import JOBS,OUT,CACHE,loadstage
from measure import score
@torch.no_grad()
def main():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    tag=sys.argv[1]
    src=JOBS/tag/'best.pt'
    assert sha(src)==read(OUT/(tag+'_fit.json'))['sha']
    extra=tag=='review'
    if extra:
        from review_head import ReviewCE
        net=ReviewCE()
    else:net=CrossEncoder()
    net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True),strict=True)
    net=net.eval().cuda();data=device_data()
    qlen=data['qlen'].cpu().numpy();dlen=data['dlen'].cpu().numpy()
    start=time.monotonic()
    for k in ('valid','test'):
        idx=split(k)['idx']
        lam=loadstage(k)['lam'][:,:50]
        lens=(qlen[idx,None]+dlen[lam]).ravel()
        ix=np.argsort(-lens,kind='stable')
        part=np.pad(ix,(0,(-len(ix))%world),mode='edge')[rank::world]
        q=torch.as_tensor(idx[part//50],device='cuda',dtype=torch.long)
        d=torch.as_tensor(lam.ravel()[part],device='cuda',dtype=torch.long)
        z=torch.empty(len(part),device='cuda')
        pos=0
        if not rank:print(tag,k,len(ix),'start',flush=True)
        with torch.autocast('cuda',dtype=torch.float16):
            while pos<len(part):
                w=(int(lens[part[pos]])+7)//8*8
                n=min(8192//w,len(part)-pos,128)
                x,att=pack(data,q[pos:pos+n],d[pos:pos+n],width=w)
                if extra:z[pos:pos+n]=net(x,att,data['qlen'][q[pos:pos+n]])
                else:z[pos:pos+n]=net(x,att)
                pos+=n
        out=[torch.empty_like(z) for _ in range(world)]
        dist.all_gather(out,z)
        if not rank:
            raw=np.empty(len(ix),np.float32)
            raw[ix]=torch.stack(out,dim=1).flatten()[:len(ix)].cpu().numpy()
            assert np.isfinite(raw).all()
            f=CACHE/f'{tag}_{k}_ce.npy'
            assert not f.exists()
            np.save(f,raw.reshape(-1,50))
            if k=='valid':
                a=score(k,tag);g=split(k)['target']
                print(tag,k,{m:hits(p,g)['10'] for m,p in a.items()},flush=True)
            print(tag,k,'scored',round(time.monotonic()-start,1),flush=True)
        dist.barrier()
    dist.destroy_process_group()
    if not rank:print('DONE',flush=True)
if __name__=='__main__':main()
