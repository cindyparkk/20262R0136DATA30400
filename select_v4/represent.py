"""Measure the held-out queries, encode independent reviews and mine training candidates."""
from fit import *
from dataio import check,hits,write
from other import views

@torch.no_grad()
def rank_rows(z,cat,multi):
    ranked=[]
    for chunk in z.split(48):
        if multi:
            scores=chunk.reshape(-1,768)@cat.T
            scores=scores.reshape(len(chunk),5,50000)
            scaled=(scores-scores.mean(2,keepdim=True))/scores.std(2,keepdim=True).clamp(min=1e-6)
            # Candidate-specific best two reviews plus a vote from all five.
            sim=.5*scaled.mean(1)+.5*scaled.topk(2,dim=1).values.mean(1)
        else:sim=chunk@cat.T
        assert torch.isfinite(sim).all()
        ranked.append(torch.argsort(sim,dim=1,descending=True,stable=True)[:,:200].cpu().numpy())
    p=np.vstack(ranked).astype(np.int32)
    check(p)
    return p

@torch.no_grad()
def main():
    model,job=sys.argv[1:3]
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    home=ROOT/'runs'/model;logfile=home/'result.json'
    info=read(logfile);cfg=info['config']
    assert info['best_epoch']==max(info['history'],key=lambda h:h['valid']['select']['10'])['epoch']
    assert sha(home/'best.pt')==info['checkpoint_sha256']
    name=model if model in ('ltg','mlm','dlm') else 'nomic'
    net=encoder(name)
    net.load_state_dict(torch.load(home/'best.pt',map_location='cpu',weights_only=True),strict=True)
    net=net.eval().cuda()
    cat=torch.from_numpy(np.load(home/'best_catalog.npy')).cuda()
    src='ltg' if name=='ltg' else 'mlm'
    budget=3072 if src=='ltg' else 6144
    sample=np.random.default_rng(394).choice(50000,128,replace=False)
    # Validate the selected checkpoint by recomputing document embeddings.
    docs=torch.from_numpy(np.load(v1.CACHE/f'{src}_ids.npy')[:50000]).cuda()
    lent=np.load(v1.CACHE/f'{src}_len.npy')[:50000]
    reread=encode_rows(net,docs,lent,sample,rank,world,budget)
    if not rank:
        sim=float((cat[sample]*reread).sum(1).min())
        assert sim>.999
        print('RESTORED',model,job,info['best_epoch'],sim,flush=True)
    del docs,reread
    tasks=[]
    if job in ('eval','full'):
        if name=='nomic':tasks += [('test','clean')]
        tasks += [('test','select')]
    if job in ('full','mine'):tasks += [('train','select')]
    if job in ('multi','mine') and name=='nomic':tasks += [(k,'single') for k in ('valid','test','train')]
    if job=='multi':assert name=='nomic'
    assert tasks
    result={}
    for k,kind in tasks:
        multi=kind=='single'
        if multi:
            raw=np.load(ROOT/'cache'/f'{k}_single.npz')
            ids,lens=torch.from_numpy(raw['x']).cuda(),raw['l']
        elif name=='nomic':
            ids,lens=queries(k,kind,cfg['query_width'])
        else:ids,lens=views(k,name)
        z=encode_rows(net,ids,lens,np.arange(len(ids)),rank,world,budget)
        if not rank:
            if multi:z=z.reshape(-1,5,768)
            assert len(z)==(16000 if k=='train' else 2000)
            if k!='train' or kind=='select':
                np.save(home/f'{k}_{kind}_q.npy',z.cpu().numpy())
            pred=rank_rows(z,cat,multi)
            np.save(home/f'{k}_{kind}_rank.npy',pred)
            if k=='train':
                y=split(k)['target']
                result[k+'_'+kind]=dict(rows=len(y),positive_in_pool=int((pred==y[:,None]).any(1).sum()))
            else: result[k+'_'+kind]=hits(pred,split(k)['target'])
            print('ENCODED',model,k,kind,len(z),flush=True)
        del z,ids
        dist.barrier()
    if not rank:
        write(ROOT/'exports'/f'{model}_{job}.json',dict(model=model,job=job,check=sim,results=result))
        print('DONE',model,job,flush=True)
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
