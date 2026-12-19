"""An explicit rank-16 interaction before the same candidate-set network. Train with OOF only."""
from safe import *
import socket,io
from aligned_attention import prepare,first,block,root,predict_tree,sources,digest,norm
from aligned_fit import torch,nn,F,Unified,claim,pack,predict,stats,reload
from evaluate import paired
from matched_stack import top,verify
from reverse_eval import read

MODES=('control','linear','multiply')
PAPER='https://arxiv.org/abs/2008.13535'
BASE='trial_refit_cross_reverse'
TREE='trial_realigned'

class Interaction(nn.Module):
    def __init__(self,project,mode):
        super().__init__()
        assert mode in MODES[1:] and project.in_features==686
        self.mode=mode
        self.primary=project
        self.reduce=nn.Linear(686,16,bias=False)
        self.expand=nn.Linear(16,686,bias=True)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)
    def forward(self,x):
        cross=self.expand(self.reduce(x))
        if self.mode=='multiply':cross=x*cross
        return self.primary(x+cross)

def create(mode):
    assert mode in MODES
    net=Unified(670,True)
    if mode!='control':
        net.rank.project[0]=Interaction(net.rank.project[0],mode)
    return net

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(233)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    p=torch.randperm(200);q=torch.randperm(96)
    counts=[];pred=[]
    for mode in MODES:
        torch.manual_seed(71176)
        m=create(mode).eval()
        counts.append(sum(b.numel() for b in m.parameters()))
        z=m(x,t,f)
        pred.append(z.detach())
        if mode=='control':continue
        edge=m.rank.project[0]
        z.square().mean().backward()
        assert edge.expand.weight.grad.abs().sum()>0
        with torch.no_grad():
            edge.expand.weight.normal_(std=.15)
            y=m(x,t,f)
            assert not torch.equal(z,y)
            assert torch.allclose(y[:,p],m(x[:,p],t[:,q],f[:,q][:,:,p]),atol=3e-5,rtol=3e-5)
            r=torch.randn((4,686))
            h=edge.expand(edge.reduce(r))
            ref=edge.primary(r+(h*r if mode=='multiply' else h))
            assert torch.equal(edge(r),ref)
    assert all(torch.equal(pred[0],b) for b in pred[1:])
    assert counts[1]==counts[2]==counts[0]+686*33
    print('identical outputs at initialization, equal parameter count, gradient and permutations PASS',counts)

def train(mode,data,target,emit):
    guard()
    torch.manual_seed(71176)
    net=create(mode).cuda()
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
            old=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=old:plan.step()
            else:skips+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==target[ii,None]).any(1).sum()])
        assert skips<5 and torch.isfinite(seen).all()
        hist.append(dict(epoch=ep+1,skips=skips,stats=(seen/len(target)).tolist()))
        emit('train',mode,ep+1,skips)
    return net,hist

def serving(data,ref):
    x,y,v,order,s,f,sv,fv=data
    ids,original,_,proof=ref
    cand=stage()['cand']
    assert np.array_equal(np.take_along_axis(cand,order,1),ids)
    z,info=read('reverse')
    assert info==get(EXP/'verify_queryeval_reverse.json')
    assert get(EXP/'verify_refit_cross_reverse.json')['equal']
    t=meta('train')
    category=root.extra(root.prepare(),t,np.arange(16000),meta('valid')['idx'],cand)
    a=np.concatenate([v,category],axis=2)
    assert digest(a)==proof
    raw=np.take_along_axis(z,np.argsort(order,axis=1),1)
    a[:,:,212:227]=first(v,raw)
    a[:,:,324:335]=block(v[:,:,324],raw)
    boosted=predict_tree(R/TREE/'model.txt',a,order)
    assert sha(R/TREE/'model.txt')==get(EXP/'aligned_audit.json')['sha']
    branch=recover_branch(boosted,ids)
    return ids,a[:,:,:335].copy(),branch,boosted

def recover_branch(boosted,ids):
    from stack_compare import recover
    a=recover(boosted,BASE,ids)
    assert digest(a)==get(EXP/'refreshed_cross.json')['reverse']['deep']
    return a

def experiment():
    guard()
    key=sys.argv[1]
    assert key in ('cross_features','repeat_cross_features')
    out=R/key
    assert not (EXP/(key+'.json')).exists()
    out.mkdir(exist_ok=False)
    t0=time.monotonic()
    def emit(*a):print(key,round(time.monotonic()-t0,1),*a,flush=True)
    data,inputs,ref,origin=prepare()
    assert origin==get(R/'aligned_fit/provenance.json')==sources()
    x,y,v,order,s,f,sv,fv=data
    assert np.array_equal(x[:,:,212],inputs[0]) and np.array_equal(x[:,:,324],inputs[1])
    assert len(y)==15230
    ids,use,deep,boosted=serving(data,ref)
    emit('ready',len(y),len(ids))
    (out/'ready').touch()
    end=time.monotonic()+1200
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>end:raise SystemExit('device reservation timeout')
        time.sleep(3)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    old,mu,sd=reload(R/'trial_dualce_deep/model.pt')
    mean,std=stats(x)
    assert torch.equal(mu,mean) and torch.equal(sd,std)
    valid=pack(use,sv,fv,mean,std)
    base=predict(old,valid,order)
    assert np.array_equal(norm(base),deep)
    fixed=.5*(norm(boosted)+deep)
    prior=verify(BASE,fixed,ids)
    gold=meta('valid')['target']
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    trainset=pack(x,s,f,mean,std)
    first=top(fixed,ids)
    emit('control',prior['hits'])
    results={};signed={}
    for mode in MODES:
        model,hist=train(mode,trainset,target,emit)
        score=predict(model,valid,order)
        buf=io.BytesIO()
        torch.save(dict(state=model.state_dict(),mean=mean,std=std),buf)
        buf.seek(0)
        restored=create(mode).cuda()
        backup=torch.load(buf,map_location='cpu',weights_only=True)
        restored.load_state_dict(backup['state'],strict=True)
        assert torch.equal(backup['mean'],mean.cpu()) and torch.equal(backup['std'],std.cpu())
        assert np.array_equal(score,predict(restored,valid,order))
        blend=.5*(norm(boosted)+norm(score))
        pred=top(blend,ids)
        if mode=='control':
            assert np.array_equal(blend,fixed)
        stats0=dict(history=hist,parameters=sum(b.numel() for b in model.parameters()),hits=r10(pred,gold),
            single=r10(top(score,ids),gold),paired=paired(pred,first,gold),vs_single=paired(top(score,ids),top(base,ids),gold),
            scores=digest(blend),attention=digest(norm(score)),n=len(ids),training=len(y),pairs=score.size)
        if mode=='multiply':stats0['vs_linear']=paired(pred,signed['linear'],gold)
        if stats0['hits']>prior['hits']:
            path=out/(mode+'.pt')
            with path.open('xb') as h:h.write(buf.getbuffer())
            assert sha(path)==hashlib.sha256(buf.getbuffer()).hexdigest()
            stats0['model']=sha(path)
        signed[mode]=pred
        results[mode]=stats0
        emit(mode,stats0['single'],stats0['hits'],stats0['paired'])
        del model,restored,backup,buf
    assert origin==sources()
    result=dict(arms=results,parent=sha(EXP/(BASE+'.json')),tree=sha(R/TREE/'model.txt'),
               protocol=sha(R/'aligned_fit/provenance.json'),script=sha(Path(__file__)),paper=PAPER,
               host=socket.gethostname().split('.')[0])
    save(EXP/(key+'.json'),result)
    emit('DONE',len(results))
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:experiment()
