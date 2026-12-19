"""Predict review-year distributions from catalog text with no review text input."""
from safe import *
from train import torch,encoder
from small_ce import Adapter
from torch import nn
from torch.nn import functional as F
from complement_audit import training_only,restrict,digest
from view_dual import parts
import gc,socket,subprocess,inspect,copy

KEY='ordinal_time'
PAPERS=['https://arxiv.org/abs/1611.05916','https://arxiv.org/abs/2106.09685']
LOW=2010
BINS=15
HEADS=5
EPOCHS=3
BATCH=32

def origin():
    guard()
    path=BASE/'finetune_v1/cache/mlm_ids.npy'
    assert sha(path)==get(BASE/'finetune_v1/split.json')['mlm']['ids_sha']
    checkpoint=BASE/'model/model.safetensors'
    assert sha(checkpoint)==get(BASE/'results/verification.json')['sha256']['model/model.safetensors']
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'small_ce','view_dual','complement_audit')},
        encoder=sha(checkpoint),loader=sha(Path(inspect.getfile(encoder))),catalog_inputs=sha(path),
        epochs=EPOCHS,batch=BATCH,heads=HEADS,low=LOW,bins=BINS,papers=PAPERS)

def products():
    path=BASE/'finetune_v1/cache/mlm_ids.npy'
    assert sha(path)==get(BASE/'finetune_v1/split.json')['mlm']['ids_sha']
    x=np.load(path,mmap_mode='r',allow_pickle=False)[:50000].astype('i4')
    assert x.shape==(50000,192) and (x[:,0]==101).all() and ((x==102).sum(1)>=1).all()
    return x

def responses(rows):
    guard()
    raw=get(BASE/'data/train_gold.json')
    z=np.asarray([[int(r['timestamp']) for r in raw[i]['reviews']] for i in rows],dtype='i8')
    assert z.shape==(len(rows),5)
    return z.astype('datetime64[ms]').astype('datetime64[Y]').astype('i4')+1970

def distribution(years):
    # First three heads describe order statistics. The last two describe all years and spread.
    s=np.sort(years,axis=1)
    assert s.shape[1]==5 and np.isfinite(s).all()
    eye=np.eye(BINS,dtype='f4')
    y=eye[(s-LOW).clip(0,BINS-1)]
    width=eye[(s[:,4]-s[:,0]).clip(0,BINS-1)]
    p=np.stack([y[:,0],y[:,2],y[:,4],y.mean(1),width],axis=1)
    assert p.shape==(len(s),HEADS,BINS) and np.allclose(p.sum(2),1.)
    return p

def criterion(logit,y):
    a=logit.float().log_softmax(2)
    ce=-(a*y).sum(2).mean()
    ordered=(a.exp()-y).cumsum(2).square().sum(2).mean()
    return ce+.60*ordered,torch.stack((ce.detach(),ordered.detach()))

def compress(p):
    assert np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(2),1.,atol=1.e-5)
    return (255.*np.sqrt(p.clip(0.,1.))).round().astype('u1')

def expand(b):
    assert b.dtype==np.uint8 and b.shape[1:]==(HEADS,BINS)
    v=b.astype('f4')**2
    assert v.sum(2).min()>0
    return v/v.sum(2,keepdims=True)

def features(p,q):
    assert q.shape==p.shape and q.shape[1:]==(HEADS,BINS)
    d=p-q
    cdf=d.cumsum(2)
    nll=-(np.log(.998*p+.002/BINS)*q).sum(2)
    r=np.concatenate((nll,(cdf**2).sum(2),np.abs(cdf.sum(2)),np.sqrt(p*q).sum(2)),1)
    assert np.isfinite(r).all() and r.shape==(len(p),HEADS*4)
    return r.astype('f4')

def partition():
    p=np.random.default_rng(67501).permutation(50000)%4
    assert np.array_equal(np.bincount(p),[12500]*4)
    return p

def split(tag):
    t=meta('train')
    if tag=='valid':
        # No validation labels enter a fit.
        return np.arange(16000),meta('valid')['idx'],stage()['cand']
    assert tag in ('0','1','2','3')
    tr,h,ids=parts(tag)
    assert not np.intersect1d(t['target'][tr],t['target'][h]).size
    return tr,t['idx'][h],ids

def select(t,tr,rows,part,k):
    guard()
    assert not np.intersect1d(t['idx'][tr],rows).size
    learn=tr[part[t['target'][tr]]!=k]
    docs=t['target'][learn]
    predict=np.flatnonzero(part==k)
    assert len(np.unique(docs))==len(docs) and not np.intersect1d(docs,predict).size
    assert .70*len(tr)<len(learn)<.8*len(tr)
    rec=dict(n=len(learn),input=digest(learn),products=digest(docs),target_panel=digest(predict),overlap=0)
    return learn,docs,predict,rec

class TimeModel(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.m=copy.deepcopy(source).requires_grad_(False)
        for block in self.m.encoder.layers[-6:]:
            for mod,names in [(block.attn,('Wqkv','out_proj')),(block.mlp,('fc11','fc12','fc2'))]:
                for n in names:setattr(mod,n,Adapter(getattr(mod,n),r=8))
            for sub in block.modules():
                if isinstance(sub,nn.LayerNorm):sub.requires_grad_(True)
        self.read=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.10),nn.Linear(768,256),nn.GELU(),nn.Dropout(.10),nn.Linear(256,HEADS*BINS))

    def forward(self,x):
        mask=x.ne(0)
        h=self.m(input_ids=x,attention_mask=mask).last_hidden_state
        pool=(h.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return self.read(pool).view(-1,HEADS,BINS).float()

def checksum(net):
    h=hashlib.sha256()
    for n,p in net.named_parameters():
        if p.requires_grad:
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def schedule(n,fold,epoch):
    p=np.random.default_rng(93512+fold*100+epoch).permutation(n)
    return np.array_split(p,(n+BATCH-1)//BATCH)

def train_one(seed,net,x,y,docs,emit,epochs=EPOCHS):
    assert y.shape==(len(docs),HEADS,BINS) and x.shape[1]==192
    torch.manual_seed(24651+seed)
    groups=[dict(params=[p for p in net.m.parameters() if p.requires_grad],weight_decay=.01),
            dict(params=list(net.read.parameters()),weight_decay=.01)]
    opt=torch.optim.AdamW(groups,lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=5000)
    net.train()
    history=[]
    steps=(len(docs)+BATCH-1)//BATCH
    for epoch in range(epochs):
        guard()
        seq=schedule(len(docs),seed,epoch)
        sums=torch.zeros(2,device='cuda')
        skips=0
        for step,sel in enumerate(seq):
            if step%40==0:guard()
            ix=epoch*steps+step
            mult=min(1.,(ix+1)/max(1,steps/5),.15+.85*(1.-ix/(epochs*steps)))
            for g,rate in zip(opt.param_groups,(2.e-4,6.e-4)):g['lr']=rate*mult
            opt.zero_grad(set_to_none=True)
            idx=torch.as_tensor(sel,device='cuda',dtype=torch.long)
            with torch.autocast('cuda',dtype=torch.float16):
                z=net(x[docs[idx]].long())
            loss,metric=criterion(z,y[idx])
            sums+=metric*len(sel)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scaler.get_scale()
            scaler.step(opt);scaler.update()
            skips+=int(scaler.get_scale()<before)
            if (step+1)%150==0:emit('fit',seed,epoch,step+1,skips)
        assert skips<6 and torch.isfinite(sums).all()
        errors=(sums/len(docs)).tolist()
        history.append(dict(rows=len(docs),updates=steps-skips,skips=skips,loss=errors,order=digest(np.concatenate(seq))))
        emit('epoch',seed,epoch,*map(lambda a:round(a,5),errors),skips)
    return history

@torch.no_grad()
def predict(net,x,rows):
    net.eval()
    chunks=[]
    for i,b in enumerate(rows.split(64)):
        if i%50==0:guard()
        with torch.autocast('cuda',dtype=torch.float16):
            z=net(x[b].long())
        chunks.append(z.softmax(2).cpu().numpy())
    p=np.concatenate(chunks)
    assert p.shape==(len(rows),HEADS,BINS)
    return p

def run(tag,key,smoke=False):
    guard()
    assert socket.gethostname().split('.')[0] in ('ai5','ai8') and int(os.environ['WORLD_SIZE'])==1
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    def emit(*a):print(key,round(time.monotonic()-start,1),*a,flush=True)
    dest=EXP/(key+'.json')
    path=D/(key+'.bytes')
    assert not dest.exists() and not path.exists()
    source=origin()
    origin_model=encoder('nomic').requires_grad_(False).eval()
    assert len(origin_model.encoder.layers)==12
    p=partition()
    catalog=products()
    x=torch.as_tensor(catalog,device='cuda')
    t=meta('train')
    if smoke:
        assert tag=='gpu' and key=='ordinal_gpu'
        torch.manual_seed(4903)
        model=TimeModel(origin_model).cuda()
        before=checksum(model)
        docs=torch.arange(128,device='cuda')
        target=distribution(np.random.default_rng(57).integers(2009,2024,size=(128,5)))
        hist=train_one(0,model,x,torch.from_numpy(target).cuda(),docs,emit,1)
        assert checksum(model)!=before and hist[0]['updates']>0
        r=predict(model,x,docs)
        assert np.array_equal(r,predict(model,x,docs))
        assert np.abs(r-expand(compress(r))).max()<.015
        emit('PASS',sum(q.numel() for q in model.parameters() if q.requires_grad),torch.cuda.max_memory_allocated()//2**20)
        return
    assert key==KEY+'_'+tag
    tr,rows,ids=split(tag)
    assert len(tr) in (12000,16000) and not np.intersect1d(rows,t['idx'][tr]).size
    year=np.zeros((len(t['idx']),5),dtype=np.int32)
    year[tr]=responses(t['idx'][tr])
    cover=np.zeros(50000,'i4')
    pred=np.zeros((50000,HEADS,BINS),'f4')
    audit=[]
    for j in range(4):
        guard()
        learn,docs,idx,rec=select(t,tr,rows,p,j)
        assert np.isin(learn,tr).all() and not cover[idx].any()
        y=distribution(year[learn])
        torch.manual_seed(4903+j)
        net=TimeModel(origin_model).cuda()
        rec['start']=checksum(net)
        history=train_one(j,net,x,torch.from_numpy(y).cuda(),torch.as_tensor(docs,dtype=torch.long,device='cuda'),emit)
        rec.update(history=history,model=checksum(net),parameters=sum(q.numel() for q in net.parameters() if q.requires_grad))
        assert rec['start']!=rec['model']
        pred[idx]=predict(net,x,torch.as_tensor(idx,device='cuda'))
        cover[idx]+=1
        audit.append(rec)
        emit('predicted',j,len(idx),torch.cuda.max_memory_allocated()//2**20)
        del net
        gc.collect();torch.cuda.empty_cache()
    assert (cover==1).all() and source==origin()
    compressed=compress(pred)
    recovered=expand(compressed)
    gap=float(np.max(np.abs(pred-recovered)))
    assert gap<.015
    record=dict(tag=tag,source=source,fit=digest(tr),rows=digest(rows),candidates=digest(ids),
        n=len(rows),proof=audit,split=digest(p),catalog=digest(catalog),
        raw=digest(pred),recovered=digest(recovered),gap=gap,probabilities=compressed.size)
    if tag!='valid':
        # Aggregate evaluation only, after the full matrix is fixed.
        _,h,other=parts(tag)
        assert np.array_equal(other,ids) and np.array_equal(t['idx'][h],rows)
        loc=t['target'][h]
        true=distribution(responses(rows))
        def measure(a):
            z=features(a[loc],true)
            return dict(nll=float(z[:,:HEADS].mean()),cdf=float(z[:,HEADS:2*HEADS].mean()),mae=float(z[:,2*HEADS+3].mean()))
        record.update(original=measure(pred),compressed=measure(recovered))
    guard()
    blob=subprocess.run(['zstd','-q','-3','-c'],input=compressed.tobytes(),stdout=subprocess.PIPE,check=True).stdout
    with path.open('xb') as f:f.write(blob)
    assert subprocess.run(['zstd','-qd','-c',str(path)],stdout=subprocess.PIPE,check=True).stdout==compressed.tobytes()
    record.update(bytes=path.stat().st_size,sha=sha(path))
    save(dest,record)
    emit('DONE',len(tr),len(rows),round(gap,7),record['bytes'])

def restore(tag):
    guard()
    key=KEY+'_'+tag
    rec=get(EXP/(key+'.json'))
    path=D/(key+'.bytes')
    assert rec['source']==origin() and sha(path)==rec['sha'] and path.stat().st_size==rec['bytes']
    t=meta('train')
    tr,rows,ids=split(tag)
    p=partition()
    assert rec['fit']==digest(tr) and rec['rows']==digest(rows) and rec['candidates']==digest(ids)
    assert rec['split']==digest(p) and rec['catalog']==digest(products())
    for j,check in enumerate(rec['proof']):
        _,_,_,a=select(t,tr,rows,p,j)
        assert all(a[k]==check[k] for k in a) and len(check['history'])==EPOCHS
    buf=subprocess.run(['zstd','-qd','-c',str(path)],stdout=subprocess.PIPE,check=True).stdout
    values=expand(np.frombuffer(buf,'u1').reshape(50000,HEADS,BINS))
    assert digest(values)==rec['recovered']
    return values,rows,ids,rec

def test():
    guard()
    torch.set_num_threads(2)
    origin()
    x=products()
    rng=np.random.default_rng(631)
    y=rng.integers(2005,2024,size=(60,5))
    q=distribution(y)
    assert np.allclose(q,distribution(y[:,rng.permutation(5)]))
    a=features(q,q)
    assert np.allclose(a[:,5:15],0.) and np.allclose(a[:,15:],1.)
    p=torch.randn(60,HEADS,BINS,requires_grad=True)
    loss,_=criterion(p,torch.from_numpy(q))
    loss.backward()
    assert torch.isfinite(p.grad).all() and p.grad.sum(2).abs().max()<1.e-5
    z=p.softmax(2).detach().numpy()
    assert np.abs(z-expand(compress(z))).max()<.015
    assert np.array_equal(np.sort(np.concatenate(schedule(9000,1,1))),np.arange(9000))
    tr,r,ids=split('0')
    t=meta('train')
    for j in range(4):
        learns,d,unseen,a=select(t,tr,r,partition(),j)
        assert len(unseen)==12500 and not np.intersect1d(t['idx'][learns],r).size
        assert a['n']==get(EXP/'review_feedback_0.json')['proof'][j]['n']
    print(KEY,'PASS time heads, compression, derivatives, catalog folds',x.shape,flush=True)

if __name__=='__main__':
    training_only()
    restrict()
    if sys.argv[1:]==['test']:test()
    else:
        assert len(sys.argv)==3 and sys.argv[1] in ('0','1','2','3','gpu','valid')
        run(sys.argv[1],sys.argv[2],sys.argv[1]=='gpu')
