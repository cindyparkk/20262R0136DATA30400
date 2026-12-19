"""Offline masked-language evidence from the original permitted NomicBERT.
Shards and output remain on the lab host. Only aggregate progress is logged.
"""
from safe import *
from train import encoder, torch, dist
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F
KT=128

def inputs():
    cache=BASE/'finetune_v1/cache'
    data=cache/'mlm_ids.npy'
    assert sha(data)==get(BASE/'finetune_v1/split.json')['mlm']['ids_sha']
    doc=np.load(data,mmap_mode='r')[:50000].astype(np.int32)
    rows=[]
    for k in ['train','valid']:
        raw=np.load(BASE/f'contrast_v3/cache/{k}_clean_384.npz')
        assert len(raw['x'])==len(meta(k)['idx'])
        rows.append(raw['x'])
    q=np.vstack(rows)
    assert doc.shape==(50000,192) and q.shape==(18000,384)
    for a in (doc,q):
        assert a.min()>=0 and a.max()<30522 and (a[:,0]==101).all()
        assert np.all(a[np.arange(len(a)),(a!=0).sum(1)-1]==102)
    return doc,q

def load_original():
    m=encoder('nomic').requires_grad_(False).eval()
    from model.modeling_hf_nomic_bert import NomicBertLMPredictionHead
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    assert tok.get_vocab_size()==30522 and tok.token_to_id('[MASK]')==103
    params=load_file(str(BASE/'model/model.safetensors'))
    cls=NomicBertLMPredictionHead(m.config)
    state={k[len('cls.predictions.'):]:v for k,v in params.items() if k.startswith('cls.predictions.')}
    assert 'decoder.weight' not in state and cls.decoder.bias is None
    state['decoder.weight']=m.embeddings.word_embeddings.weight.detach()
    cls.load_state_dict(state,strict=True)
    cls.decoder.weight=m.embeddings.word_embeddings.weight
    cls.requires_grad_(False).eval()
    return m,cls

@torch.no_grad()
def infer(m,head,x):
    b,n=x.shape
    # Five disjoint subsets. Each eligible token is hidden once.
    valid=x>103
    out=torch.zeros_like(x,dtype=torch.uint8)
    seen=torch.zeros_like(x,dtype=torch.bool)
    top=torch.zeros((b,30522),device=x.device)
    lens=x.ne(0)
    idx=torch.arange(n,device=x.device)
    for j in range(5):
        use=valid&(idx[None,:]%5==j)
        masked=x.masked_fill(use,103)
        at=idx[j::5]
        with torch.autocast('cuda',dtype=torch.float16):
            h=m(input_ids=masked,attention_mask=lens).last_hidden_state
            logits=head(h[:,at])[:,:,:30522]
        logp=logits.float().log_softmax(-1)
        surprise=-logp.gather(2,x[:,at,None]).squeeze(-1)
        out[:,at]=((surprise*8.).round().clip(0,255)*valid[:,at]).byte()
        top=torch.maximum(top,(logp.exp()*valid[:,at,None]).amax(1))
        seen|=use
    assert torch.equal(seen,valid)
    # Keep indirect associations only, and omit special and padding tokens.
    top.scatter_(1,x,0.)
    top[:,:104]=0.
    values,terms=top.topk(KT,dim=1)
    assert torch.isfinite(values).all()
    return terms.short(),values.sqrt().half(),out

@torch.no_grad()
def collect(m,head,values,rank,world,key,emit):
    assert len(values)%world==0
    lens=(values!=0).sum(1)
    order=np.argsort(-lens,kind='stable')
    part=order[rank::world]
    n=len(part)
    x=torch.as_tensor(values[part],device='cuda',dtype=torch.long)
    ids=torch.empty((n,KT),device='cuda',dtype=torch.int16)
    mass=torch.empty((n,KT),device='cuda',dtype=torch.float16)
    self_info=torch.zeros_like(x,dtype=torch.uint8)
    i=0
    next_msg=0
    while i<n:
        guard()
        if i>=next_msg:
            emit('encode',key,i*world,len(values))
            next_msg=i+max(1,n//8)
        width=max(8,(int(lens[part[i]])+7)//8*8)
        end=min(n,i+min(96,4096//width))
        ids[i:end],mass[i:end],self_info[i:end,:width]=infer(m,head,x[i:end,:width])
        i=end
    def gather(t):
        # NCCL supports int32 more widely than int16.
        payload=t.int() if t.dtype==torch.int16 else t
        parts=[torch.empty_like(payload) for _ in range(world)]
        dist.all_gather(parts,payload)
        if not rank:
            out=torch.stack(parts,dim=1).flatten(0,1).to(t.dtype).cpu().numpy()
            recovered=np.empty_like(out)
            recovered[order]=out
            assert np.array_equal(recovered[part],t.cpu().numpy())
            return recovered
    return tuple(map(gather,(ids,mass,self_info)))

def run():
    guard()
    mode,key=sys.argv[1:]
    assert (mode,key)==('base','mlm_expand')
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world in (4,8)
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(7831)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*v):
        if not rank:print(key,round(time.monotonic()-start,1),*v,flush=True)
    docs,q=inputs()
    net,head=load_original()
    net.cuda();head.cuda()
    report={}
    for label,arr in [('doc',docs),('q',q)]:
        outputs=collect(net,head,arr,rank,world,label,emit)
        if not rank:
            hashes=[]
            for suffix,v in zip(('idx','mass','info'),outputs):
                p=D/f'mlm_{label}_{suffix}.npy'
                persist(p,v)
                hashes.append(sha(p))
            report[label]=dict(n=len(arr),input=hashlib.sha256(arr.tobytes()).hexdigest(),hashes=hashes)
        dist.barrier()
    if not rank:
        save(EXP/'mlm_expand.json',dict(data=report,script=sha(Path(__file__)),base=sha(BASE/'model/model.safetensors')))
        emit('DONE',len(docs),len(q))
    dist.destroy_process_group()

def test():
    guard()
    torch.set_num_threads(2)
    m,h=load_original()
    assert m.embeddings.word_embeddings.weight.data_ptr()==h.decoder.weight.data_ptr()
    assert not any(p.requires_grad for p in h.parameters())
    a,b=inputs()
    print('masked prediction head, tied weights and input lengths verified',len(a),len(b))
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
