"""Message passing with candidate-specific leave-one-out catalog ridge operators."""
from safe import *
from term_flow import torch,nn,F,Flow,cpu,claim,stats,pack,predict,norm,top,paired,digest,code
from local_kernel import graphs,ridge,context,parts,source,threadpool_limits,RIDGE,PAPERS
import io,gc
KEY='kernel_flow'
MODES=('single','shuffled','full','masked')
CONTROL='trial_checked_flow_linked_tail'

def provenance():
    return dict(script=sha(Path(__file__)),parent=sha(EXP/'term_flow.json'),code=code(),
                kernel=source(),paper=PAPERS,ridge=RIDGE,
                proof=[sha(EXP/f'local_kernel_{t}.json') for t in '0123'])

class Contextual(Flow):
    def __init__(self):
        super().__init__('linked')
        self.context=nn.Linear(64,64,bias=False)
        nn.init.zeros_(self.context.weight)

    def forward(self,x,t,flags,graph):
        m=self.messages(x,flags)
        w=self.word(t)+self.receive(torch.cat([t,m],2))
        w=(w*t[:,:,15:16]).view(len(t),-1,8)
        mask=flags[:,:,:,None].bitwise_and(self.bits).ne(0).permute(0,2,1,3).flatten(2)
        with torch.autocast(x.device.type,enabled=False):
            raw=mask.float().bmm(w.float())
        r=(raw-raw.mean(1,keepdim=True))/(raw.std(1,unbiased=False,keepdim=True)+.12)
        h=self.rank.project(torch.cat([x,raw.clamp(-12,12)*.25,r.clamp(-6,6)],-1))
        b,n,_=h.shape
        q,k,v=self.rank.qkv(self.rank.norm(h)).view(b,n,3,4,16).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v)
        h=h+self.rank.out(z.transpose(1,2).reshape(b,n,64))
        # A parallel, fixed signed propagation of the same learned value vectors.
        message=graph.bmm(v.transpose(1,2).reshape(b,n,64))
        h=h+self.context(message)
        return self.rank.head(h+self.rank.ff(h)).squeeze(-1).float()

def test():
    guard()
    torch.set_num_threads(2)
    rng=np.random.default_rng(396)
    graph=[]
    for i in range(3):
        f=rng.standard_normal((200,80))*.1
        w=ridge(f@f.T)
        assert np.all(w.diagonal()==0.) and np.allclose(w.sum(1),1.)
        graph.append(w)
    torch.manual_seed(87)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31)
    t[:,:,15]=1.
    flags=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    a=torch.tensor(np.array(graph),dtype=torch.float32)
    torch.manual_seed(71176)
    old=Flow('linked').eval()
    torch.manual_seed(71176)
    net=Contextual().eval()
    assert torch.equal(old(x,t,flags),net(x,t,flags,a))
    with torch.no_grad():net.context.weight.normal_(std=.05)
    p=torch.randperm(200)
    z=net(x,t,flags,a)
    u=net(x[:,p],t,flags[:,:,p],a[:,p][:,:,p])
    assert torch.allclose(z[:,p],u,atol=3.e-5,rtol=2.e-5)
    assert not torch.allclose(net(x,t,flags,a[:,p][:,:,p]),z)
    z.square().mean().backward()
    assert net.context.weight.grad.abs().sum()>0 and all(torch.isfinite(p.grad).all() for p in net.parameters())
    print(KEY,'initial equivalence, message change, gradients and permutation PASS',sum(p.numel() for p in net.parameters()))

def panel(ctx,tag,keep=None,emit=lambda *args:None):
    guard()
    q,d=ctx
    if tag=='valid':
        rows=meta('valid')['idx']
        ids=stage()['cand']
        ix=np.arange(len(rows))
        assert keep is None
    else:
        tr,h,ids=parts(tag)
        t=meta('train')
        rows=t['idx'][h]
        a=get(EXP/f'local_kernel_{tag}.json')
        assert a['source']==source() and [digest(v) for v in (tr,h,ids)]==[a[k] for k in ('fit','held','candidates')]
        assert not np.intersect1d(rows,t['idx'][tr]).size
        ix=np.flatnonzero(keep)
    rng=np.random.default_rng(18027+(4 if tag=='valid' else int(tag)))
    perm=np.stack([rng.permutation(200) for _ in rows])
    mats=np.empty((3,len(ix),200,200),'f2')
    with threadpool_limits(1,user_api='blas'):
        for i,j in enumerate(ix):
            if i%128==0:guard()
            if i%1000==0:emit('graph',tag,i)
            r=rows[j]
            full,cut=graphs(d[ids[j]],q.indices[q.indptr[r]:q.indptr[r+1]])
            p=perm[j]
            masked=ridge(cut)
            mats[0,i]=masked[p][:,p]
            mats[1,i]=ridge(full)
            mats[2,i]=masked
    assert not mats.diagonal(axis1=2,axis2=3).any()
    assert np.abs(mats.sum(3,dtype='f4')-1.).max()<.01
    assert np.isfinite(mats).all() and not np.array_equal(mats[0],mats[2])
    return mats,dict(tag=tag,n=len(ix),panel=digest(ids),sha=digest(mats))

def prepare(y,emit):
    ctx=context()
    fit=np.empty((3,len(y),200,200),'f2')
    t=meta('train')
    start=0
    evidence=[]
    for tag in '0123':
        guard()
        _,h,ids=parts(tag)
        z=ids==t['target'][h,None]
        keep=z.any(1)
        end=start+int(keep.sum())
        assert np.array_equal(y[start:end],z[keep].argmax(1))
        a,proof=panel(ctx,tag,keep,emit)
        fit[:,start:end]=a
        evidence.append(proof)
        del a
        start=end
    assert start==len(y)
    val,note=panel(ctx,'valid',emit=emit)
    return fit,val,evidence+[note]

@torch.no_grad()
def replay(net,data,order):
    if len(data)==3:return norm(predict(net,data,order))
    net.eval()
    x,t,f,w=data
    s=torch.cat([net(a.float(),b.float(),c,g.float()) for a,b,c,g in zip(*(v.split(32) for v in data))])
    assert torch.isfinite(s).all()
    p=torch.arange(199,-1,-1,device=x.device)
    alt=net(x[:32,p].float(),t[:32].float(),f[:32,:,p],w[:32,p][:,:,p].float())
    assert torch.allclose(alt,s[:32,p],atol=5.e-5,rtol=2.e-5)
    return norm(np.take_along_axis(s.cpu().numpy(),order,1))

def network(mode):
    return (Flow('linked') if mode=='single' else Contextual()).cuda()

def learn(mode,data,target,emit):
    guard()
    torch.manual_seed(71176)
    net=network(mode)
    torch.cuda.manual_seed(71176)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012,fused=True)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,epochs=7,steps_per_epoch=(len(target)+63)//64,pct_start=.12)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2400)
    hist=[]
    for ep in range(7):
        guard()
        net.train()
        seen=torch.zeros(2,device='cuda')
        seq=torch.as_tensor(np.random.default_rng(700+ep).permutation(len(target)),device='cuda')
        skips=0
        for j,ii in enumerate(seq.split(64)):
            if j%50==0:guard()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=net(*(a[ii] for a in data))
            loss=F.cross_entropy(z,target[ii])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=before:plan.step()
            else:skips+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==target[ii,None]).any(1).sum()])
        assert skips<5 and torch.isfinite(seen).all()
        hist.append(dict(epoch=ep+1,skips=skips,stats=(seen/len(target)).tolist()))
        emit('train',mode,ep+1,skips)
    return net,hist

def run():
    guard()
    assert sys.argv[1:]==[KEY]
    origin=provenance()
    before=get(EXP/'term_flow.json')
    assert before['source']==code()
    out=R/KEY
    dest=EXP/(KEY+'.json')
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    train,y,valid,ids,order,trees=cpu(emit)
    assert np.array_equal(np.take_along_axis(ids,np.argsort(order,1),1),stage()['cand'])
    gc.collect()
    fixed,validation,proof=prepare(y,emit)
    emit('ready',len(y),len(ids))
    (out/'ready').touch()
    stop=time.monotonic()+3000
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('gpu claim wait expired')
        time.sleep(4)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    mean,std=stats(train[0])
    data=pack(*train,mean,std)
    held=pack(*valid,mean,std)
    del train,valid
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    training={};values={};deep={}
    snapshots={}
    for j,mode in enumerate(MODES):
        guard()
        augmented=data if j==0 else (*data,torch.from_numpy(fixed[j-1]).cuda())
        subset=held if j==0 else (*held,torch.from_numpy(validation[j-1]).cuda())
        net,hist=learn(mode,augmented,target,emit)
        z=replay(net,subset,order)
        if mode=='single':
            base=before['training']['linked']
            assert hist==base['history'] and digest(z)==base['deep']
            p=R/before['run']/'linked.pt'
            assert sha(p)==base['model']
            buf=p.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mean,std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        blob=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert torch.equal(blob['mean'],mean.cpu()) and torch.equal(blob['std'],std.cpu())
        clone=network(mode)
        clone.load_state_dict(blob['state'],strict=True)
        assert np.array_equal(z,replay(clone,subset,order))
        assert all(torch.equal(a.cpu(),blob['state'][k]) for k,a in net.state_dict().items())
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,parameters=sum(t.numel() for t in net.parameters()),deep=digest(z))
        for level,tree in trees.items():values[mode+'_'+level]=.5*(norm(tree)+z)
        deep[mode]=z
        del blob,clone,net,augmented,subset
    gold=meta('valid')['target']
    ranked={k:top(v,ids) for k,v in values.items()}
    best=np.load(D/(CONTROL+'_top10.npy'))
    assert np.array_equal(best,ranked['single_tail']) and r10(best,gold)==1603
    reports={}
    for name,r in ranked.items():
        mode,level=name.split('_')
        scores=digest(values[name])
        if mode=='single':assert scores==before['arms']['linked_'+level]['scores']
        reports[name]=dict(hits=r10(r,gold),tree_hits=r10(top(trees[level],ids),gold),
             deep_hits=r10(top(deep[mode],ids),gold),scores=scores,tree=digest(trees[level]),
             vs_best=paired(r,best,gold),vs_single=paired(r,ranked['single_'+level],gold),
             vs_shuffled=paired(r,ranked['shuffled_'+level],gold))
        emit(name,reports[name]['hits'],reports[name]['deep_hits'])
    guard()
    assert origin==provenance()
    saved=[]
    for mode,b in snapshots.items():
        if max(reports[mode+'_'+s]['hits'] for s in trees)>1603:
            path=out/(mode+'.pt')
            with path.open('xb') as fp:fp.write(b)
            assert sha(path)==training[mode]['model']
            saved.append(mode)
    save(dest,dict(proof=proof,saved=saved,source=origin,n=len(gold),kept=len(y),control=sha(EXP/(CONTROL+'.json')),
                   training=training,arms=reports))
    emit('DONE',len(reports))

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
