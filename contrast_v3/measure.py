"""Controlled retrieval evaluation. Use original products for every preprocessing arm."""
from adapt import *
from dataio import write
@torch.no_grad()
def main():
    part,model,mode=sys.argv[1:4]
    assert part in ('valid','test')
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    path=old.ROOT/'runs/nomic' if model=='baseline' else ROOT/'runs'/model
    result=read(path/'result.json')
    assert sha(path/'best.pt')==result['checkpoint_sha256']
    net=encoder('nomic')
    net.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True),strict=True)
    net=net.cuda().eval()
    record={}
    t=split(part)
    if mode=='sweep':
        assert part=='valid'
        variants=[(kind,w) for w in (192,384) for kind in ('raw','clean','compact','focus')]
    else:
        variants=[(k.split('_')[0],int(k.split('_')[1])) for k in mode.split(',')]
    asym=result['config'].get('loss')=='full_catalog'
    products=old.ROOT/'runs/nomic' if asym else path
    cat=torch.from_numpy(np.load(products/'best_catalog.npy')).cuda()
    sample=np.random.default_rng(329).choice(50000,128,replace=False)
    ids,lens=load_data()
    if asym:
        # The fixed tower uses v1 products. Check the learned tower against cached validation vectors.
        ref=np.load(CACHE/('valid_'+result['config']['mode']+'.npz'))
        check=encode_rows(net,torch.as_tensor(ref['x'],device='cuda'),ref['l'],np.arange(128),rank,world,6144)
        gold=torch.from_numpy(np.load(path/'valid_q.npy')[:128]).cuda()
    else:
        check=encode_rows(net,ids,lens,sample,rank,world,8192)
        gold=cat[sample]
    if not rank:
        sim=(gold*check).sum(1).min().item()
        assert sim>.999
        print('CHECKPOINT',model,sim,flush=True)
    for kind,width in variants:
        tag=f'{kind}_{width}'
        raw=np.load(CACHE/f'{part}_{tag}.npz')
        ids=torch.as_tensor(raw['x'],device='cuda')
        z=encode_rows(net,ids,raw['l'],np.arange(len(ids)),rank,world,6144)
        if not rank:
            pred,hits=retrieve(z,cat,t['target'])
            if tag=='raw_192' and part=='valid' and (model=='baseline' or result['config'].get('mode') in ['continue','aug','hard','combined']):
                ref=np.load(path/('valid_'+str(result['best_epoch'])+'.npy'))
                print('numeric recheck',int(((ref[:,:10]==t['target'][:,None]).any(1)!=(pred[:,:10]==t['target'][:,None]).any(1)).sum()))
            np.save(CACHE/f'{part}_{model}_{tag}_rank.npy',pred)
            np.save(CACHE/f'{part}_{model}_{tag}_q.npy',z.cpu().numpy())
            print(part,model,tag,hits,flush=True)
            record[tag]=hits
        dist.barrier()
    if not rank:
        write(ROOT/'exports'/f'{part}_{model}{sys.argv[4] if len(sys.argv)>4 else str()}.json',dict(model=model,part=part,min_cos=sim,scores=record))
        print('DONE',flush=True)
    dist.destroy_process_group()
if __name__=='__main__':main()
