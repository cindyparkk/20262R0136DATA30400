"""Frozen NomicBERT-2048 encoder. Each GPU gets a strided shard of length-sorted inputs."""
import argparse, json, os, time, socket
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from safetensors.torch import load_file
from model.modeling_hf_nomic_bert import NomicBertConfig, NomicBertModel

def load_encoder():
    m=NomicBertModel(NomicBertConfig.from_pretrained("model",local_files_only=True),add_pooling_layer=False)
    state=load_file('model/model.safetensors')
    keep={k[5:]:v for k,v in state.items() if k.startswith('bert.')}
    assert len(keep)==112 and all(k.startswith(('cls.predictions.','bert.')) for k in state)
    m.load_state_dict(keep,strict=True)
    assert sum(p.numel() for p in m.parameters())==136731648
    m.eval().requires_grad_(False)
    return m

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('rank',type=int)
    ap.add_argument('world',type=int)
    ap.add_argument('--tokens',type=int,default=8192)
    args=ap.parse_args()
    rank,world=args.rank,args.world
    assert 0<=rank<world and args.tokens>=2048
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(304)
    device='cuda:0'
    print('host',socket.gethostname(),'GPU',os.environ.get('CUDA_VISIBLE_DEVICES'),torch.cuda.get_device_name(0))
    m=load_encoder().to(device)
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    lengths=np.load('work/lengths.npy')
    assert len(lengths)==170000
    offsets=np.r_[0,np.cumsum(lengths)]
    ids=np.memmap('work/ids.bin',mode='r',dtype=np.int32)
    assert len(ids)==offsets[-1]
    order=np.argsort(-lengths,kind='stable')[rank::world]
    # 0 final-layer mean, 1 layer-6 mean, 2 CLS, 3 first+last mean.
    out=np.empty((len(order),4,768),np.float32)
    pooled={}
    def pool(x):
        return (x * mask.unsqueeze(-1)).sum(1,dtype=torch.float32) / counts
    def capture(k):
        def hook(module,inputs,result):
            pooled[k]=pool(result[0])
        return hook
    for k in (0,5):
        m.encoder.layers[k].register_forward_hook(capture(k))
    j=0
    last_print=0
    with torch.autocast('cuda',dtype=torch.float16):
        while j<len(order):
            width=(int(lengths[order[j]])+7)//8*8
            rows=order[j:j+min(256,args.tokens//width)]
            xx=np.zeros((len(rows),width),dtype=np.int32)
            for ii,r in enumerate(rows):
                xx[ii,:lengths[r]]=ids[offsets[r]:offsets[r+1]]
            x=torch.from_numpy(xx).to(device, dtype=torch.long)
            mask=x.ne(0)
            counts=mask.sum(dim=1,keepdim=True)
            y=m(input_ids=x,attention_mask=mask).last_hidden_state
            mean=pool(y)
            result=torch.stack([mean,pooled[5],y[:,0].float(),(pooled[0]+mean)*.5],dim=1)
            out[j:j+len(rows)]=normalize(result.float(),dim=2).cpu().numpy()
            if j==0:
                assert np.isfinite(out[:len(rows)]).all()
                print('first batch',len(rows),width,'elapsed',round(time.monotonic()-start,1))
            j+=len(rows)
            if time.monotonic()-last_print>=25 or j==len(order):
                last_print=time.monotonic()
                print('progress',j,len(order),'tokens',int(lengths[order[:j]].sum()),'elapsed_s',round(last_print-start,1))
    assert np.isfinite(out).all() and np.allclose(np.linalg.norm(out,axis=2),1,atol=1e-5)
    path=Path(f'work/vectors-{rank:02d}.npz')
    stage=path.with_suffix('.partial')
    with stage.open('wb') as f:
        np.savez(f,rows=order,vectors=out,world=world)
    stage.replace(path)
    print('DONE',rank,'peak MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    main()
