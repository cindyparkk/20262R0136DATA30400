"""Reconstitute the course-data caches using only local files and verified parameters."""
from pathlib import Path
import os,sys,json,numpy as np,hashlib,subprocess
ROOT=Path(__file__).resolve().parent
def run(cwd,*args):
    subprocess.run([sys.executable,'-B',*args],cwd=cwd,check=True)
def consume_weights():
    from safe import guard,sha
    guard()
    for line in (ROOT/'MODEL_SHA256SUMS').read_text().splitlines():
        key,name=line.split()
        if sha(ROOT/name)!=key:raise RuntimeError('Wrong parameter file: '+name)
    print('Verified selected checkpoints',flush=True)
def prepare():
    from prepare import SHA
    consume_weights()
    for k,h in SHA.items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h
    for d in ['results','contrast_v3/exports','contrast_v3/cache','oof_v5/cache','rerank_v1/cache',
              'submission_v1/cache','submission_v1/data','frozen_compare/mlm/work','frozen_compare/ltg/work']:
        (ROOT/d).mkdir(exist_ok=True,parents=True)
    (ROOT/'results/verification.json').write_text(json.dumps({'sha256':SHA}))
    for p,v in [('submission_v1/data/test_queries.json','data/test_queries.json'),
                ('frozen_compare/mlm/data','data'),('frozen_compare/ltg/data','data')]:
        src,dst=ROOT/v,ROOT/p
        assert src.exists()
        if not dst.exists():dst.symlink_to(src)
        assert dst.samefile(src)
    for model in ['mlm','ltg']:
        run(ROOT/'frozen_compare'/model,'../prepare.py')
    run(ROOT/'finetune_v1','prepare.py')
    run(ROOT/'rerank_v1','lexical.py')
    run(ROOT/'rerank_v1','-c','from ce_data import build;build()')
    run(ROOT/'oof_v5','-c','from review_head import make_idf;make_idf()')
    run(ROOT/'contrast_v3','clean.py','train','valid')
    run(ROOT/'contrast_v3','-c',"from salience import *;np.save(CACHE/'term_weights.npy',weights())")
    for k in ['word','bm25','bigram','char4']:
        run(ROOT/'submission_v1','sparse_query.py',k)
    print('All lexical and token caches ready')
def catalog_vectors():
    """Reconstruct the original 2- or 4-way length-sorted batches on one CUDA device."""
    from safe import guard
    import neural as n,torch
    from train import embed
    from rankers import models
    guard()
    with torch.no_grad():
        for k,which in models().items():
            dest=ROOT/'select_v4/runs'/which/'best_catalog.npy'
            if dest.exists():
                a=np.load(dest,mmap_mode='r')
                assert a.shape==(50000,768) and np.isfinite(a).all()
                continue
            net=n.dual(k).cuda()
            tag='ltg' if k=='ltg' else 'mlm'
            prefix=ROOT/'finetune_v1/cache'
            ids=torch.from_numpy(np.load(prefix/(tag+'_ids.npy'))[:50000]).cuda()
            lens=np.load(prefix/(tag+'_len.npy'))[:50000]
            order=np.argsort(-lens,kind='stable')
            chunks=2 if k in ('mlm','dlm') else 4
            out=np.empty((50000,768),'f4')
            for shard in range(chunks):
                rows=order[shard::chunks]
                j=0
                while j<len(rows):
                    width=(int(lens[rows[j]])+7)//8*8
                    batch=rows[j:j+min(160,(3072 if k=='ltg' else 8192)//width)]
                    x=ids[torch.as_tensor(batch,device='cuda'),:width].long()
                    mask=torch.arange(width,device='cuda')[None,:]<torch.as_tensor(lens[batch],device='cuda')[:,None]
                    out[batch]=embed(net,x,mask).cpu().numpy()
                    j+=len(batch)
            assert np.isfinite(out).all() and abs(np.linalg.norm(out,axis=1)-1.).max()<1.e-4
            with dest.open('xb') as f:np.save(f,out)
            print('Catalog',k,len(out),flush=True)
            del net,ids,out
            torch.cuda.empty_cache()
if __name__=='__main__':
    os.umask(0o077)
    {'check':consume_weights,'cache':prepare,'vectors':catalog_vectors}[sys.argv[1]]()
