"""Control for mining on seen queries, with the same four original retriever architectures."""
from common5 import *
import sys
def control():
    from rankers import rrf
    a={m:np.load(CACHE/f'{m}_seen.npy') for m in M}
    a['word']=np.load(LEX/'word.npy',mmap_mode='r')[split('train')['idx']]
    p,s=rrf(a,False)
    np.save(CACHE/'seen.npy',p)
    export_groups(p,'seen')
def encode(m):
    from train import torch,dist,os,encoder,sha,encode_rows,retrieve
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    folder=F/'runs'/m
    assert sha(folder/'best.pt')==read(folder/'result.json')['checkpoint_sha256']
    net=encoder(m)
    net.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    net.cuda().eval()
    tok='ltg' if m=='ltg' else 'mlm'
    x=torch.from_numpy(np.load(F/'cache'/f'{tok}_ids.npy')).cuda()
    l=np.load(F/'cache'/f'{tok}_len.npy')
    s=split('train');rows=50000+s['idx']
    z=encode_rows(net,x,l,rows,rank,world,3072 if m=='ltg' else 6144)
    if not rank:
        cat=torch.from_numpy(np.load(folder/'best_catalog.npy')).cuda()
        pred=np.vstack([retrieve(q,cat,t)[0] for q,t in zip(z.split(2000),np.split(s['target'],8))])
        check(pred)
        np.save(CACHE/f'{m}_seen.npy',pred)
        print('DONE',m,hits(pred,s['target']),flush=True)
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':
    if sys.argv[1]=='collect':control()
    else:encode(sys.argv[1])
