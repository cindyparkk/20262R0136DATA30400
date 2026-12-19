"""Rescore a fixed sample on CPU in FP32 and verify the intended parameter updates."""
from ce_train import *
from common5 import JOBS,OUT,CACHE,loadstage
from review_head import ReviewCE
import gc
@torch.no_grad()
def run(tags):
    torch.set_num_threads(6)
    torch.manual_seed(304)
    init=torch.load(RUN/'ce/epoch2.pt',map_location='cpu',weights_only=True)
    raw={k:torch.as_tensor(a,dtype=torch.long) for k,a in np.load(C/'input.npz').items()}
    idx={}
    for k in ['valid','test']:
        loc=np.random.default_rng(315).choice(100000,24,replace=False)
        r,c=loc//50,loc%50
        q=torch.as_tensor(split(k)['idx'][r],dtype=torch.long)
        d=torch.as_tensor(loadstage(k)['lam'][r,c],dtype=torch.long)
        idx[k]=(q,d,r,c)
    for tag in tags:
        net=ReviewCE() if tag=='review' else CrossEncoder()
        current=torch.load(JOBS/tag/'best.pt',map_location='cpu',weights_only=True)
        count=0
        for key,p in init.items():
            changed=not torch.equal(p,current[key])
            if changed:count+=p.numel()
            if tag in ('mixed','review') and not key.startswith(('model.encoder.layers.9.','model.encoder.layers.10.','model.encoder.layers.11.','head.')):
                assert not changed,key
        assert count>0 and not torch.equal(init['head.weight'],current['head.weight'])
        if tag=='review':assert current['evidence.final.3.weight'].abs().sum().item()>0
        net.load_state_dict(current,strict=True)
        net.eval()
        summary=dict(changed_tensor_parameters=count)
        for k,(q,d,r,c) in idx.items():
            x,mask=pack(raw,q,d)
            vals=[]
            for i in range(0,len(q),4):
                sl=slice(i,i+4)
                args=[x[sl],mask[sl]]
                if tag=='review':args.append(raw['qlen'][q[sl]])
                vals.extend(net(*args).tolist())
            ref=np.load(CACHE/f'{tag}_{k}_ce.npy')[r,c]
            dif=np.abs(np.asarray(vals)-ref)
            corr=float(np.corrcoef(vals,ref)[0,1])
            summary[k]=dict(n=len(q),pearson=corr,mae=float(dif.mean()),max_abs=float(dif.max()))
            assert corr>.999 and dif.mean()<.04,summary[k]
        write(OUT/f'{tag}_rescore.json',summary)
        print('PASS',tag,summary,flush=True)
        del net,current
        gc.collect()
if __name__=='__main__':run(sys.argv[1:])
