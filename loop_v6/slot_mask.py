"""Predict hidden catalog title values versus natural alternatives with an offline frozen model."""
from safe import *
from variant_fields import (parts,digest,read,saved,base,standard,paired,logsumexp,
                            threadpool_limits,training_only,restrict,shuffle)
from mlm_fields import load_original,torch,Tokenizer
from catalog_words import CLEAN
from prob_compare import fit
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import gc
KEY='slot_mask'
PAPERS=['https://aclanthology.org/2023.findings-acl.373/','https://aclanthology.org/2023.acl-short.80/']
TOP=40
WIDTH=64
MASKS=3
RIVALS=6
MODES=('text','literal','shuffled','plain','value','rival','indirect','both')
CONTEXTS=((-2,-1,1,2),(-1,1),(-2,-1),(1,2))

def origin():
    m=BASE/'model/model.safetensors'
    assert sha(m)==get(BASE/'results/verification.json')['sha256']['model/model.safetensors']
    assert sha(CLEAN)=='4f8f4115119affbba967f68026b56d7505f69bfe2c4597ca2edd68e75a706c07'
    return dict(code={n:sha(ROOT/(n+'.py')) for n in (KEY,'variant_fields','local_kernel','selected_counts',
         'prob_compare','mlm_fields','stack_folds')},pretrained=sha(m),queries=sha(CLEAN),
         catalog=sha(BASE/'data/catalog.json'),papers=PAPERS,limit=TOP,masked=MASKS,rivals=RIVALS)

def construct(rows,chosen,cont):
    # A missing token can have several contexts. Prefer an exact four-token context
    # and keep replacement values that are absent from the remainder of this title.
    n=len(rows)
    freq=Counter()
    for s in rows:freq.update(set(s))
    out=np.zeros((n,WIDTH),'i4')
    pos=np.zeros((n,MASKS),'i4')
    values=np.zeros((n,MASKS,1+RIVALS),'i4')
    priorities=[{} for _ in rows]
    for kind,offsets in enumerate(CONTEXTS):
        slots=defaultdict(list)
        for i,s in enumerate(rows):
            if i%5000==0:guard()
            for j,w in enumerate(s):
                if not chosen[w] or (j+1<len(s) and cont[s[j+1]]) or freq[w]<2:continue
                if j+min(offsets)<0 or j+max(offsets)>=len(s):continue
                a=tuple(s[j+k] for k in offsets)
                if not any(t>103 and chosen[t] for t in a):continue
                slots[a].append((i,j,w))
        for items in slots.values():
            if not 2<=len(items)<=64:continue
            f=Counter(w for _,_,w in items)
            if len(f)<2:continue
            ordered=sorted(f,key=lambda w:(-f[w],w))
            for i,j,w in items:
                if rows[i].count(w)!=1:continue
                alt=[v for v in ordered if v not in rows[i]][:RIVALS]
                if not alt:continue
                merit=(4 if kind==0 else 2 if kind==1 else 1,np.log((len(items)+1)/(1+f[w])),
                       -freq[w],-kind)
                if j not in priorities[i] or priorities[i][j][0]<merit:
                    priorities[i][j]=(merit,w,alt)
        del slots
    for i,s in enumerate(rows):
        out[i,:len(s)+2]=[101]+s+[102]
        for k,(j,(_,w,alt)) in enumerate(sorted(priorities[i].items(),key=lambda v:v[1][0],reverse=True)[:MASKS]):
            pos[i,k]=j+1
            values[i,k,:1+len(alt)]=[w]+alt
            out[i,j+1]=103
    assert ((values[:,:,0]>0)==(pos>0)).all()
    assert ((pos>0)==(values[:,:,1]>0)).all() and (out==103).sum()==(pos>0).sum()
    return out,pos,values

def catalog():
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    tok.no_padding();tok.no_truncation()
    assert tok.token_to_id('[MASK]')==103 and tok.get_vocab_size()==30522
    words=[tok.id_to_token(i) for i in range(30522)]
    chosen=[i>103 and w.isalnum() and w not in ENGLISH_STOP_WORDS and (len(w)>1 or w.isdigit()) for i,w in enumerate(words)]
    cont=[w.startswith('##') for w in words]
    data=get(BASE/'data/catalog.json')
    assert len(data)==50000
    rows=[]
    for i in range(0,50000,1000):
        guard()
        for e in tok.encode_batch([d['title'] or '' for d in data[i:i+1000]],add_special_tokens=False):
            # Do not cut inside the last word.
            s=e.ids
            n=min(len(s),WIDTH-2)
            while 0<n<len(s) and cont[s[n]]:n-=1
            rows.append([v if v>103 else 100 for v in s[:n]])
    return construct(rows,chosen,cont)

def test():
    guard()
    rows=[[110,111,t,113,114] for t in [121,122,123,122,121,123]]+[[110,111,121,145,113,114],[]]
    a=[i>=104 for i in range(180)]
    cont=[i==145 for i in range(180)]
    a[145]=False
    x,p,v=construct(rows,a,cont)
    assert (p[:6,0]==3).all() and (x[:6,3]==103).all() and not p[6,0] and not p[7,0]
    assert all(set(r[:3])=={121,122,123} for r in v[:6,0])
    idx=[1,2,5,4,3,6,0,7]
    b=construct([rows[i] for i in idx],a,cont)
    assert all(np.array_equal(src[idx],dst) for src,dst in zip((x,p,v),b))
    q=torch.tensor([[101,121,102],[101,123,102]])
    g=torch.tensor(v[:2]).long()
    r=torch.zeros((2,MASKS,RIVALS+1))
    t=r.clone();t[0,0,0]=1.;t[1,0,1]=1.
    z=signals(r,t,g,q)
    assert z.shape==(2,12) and torch.isfinite(z).all()
    assert z[0,1]==1 and z[1,2]==1 and z[0,7]>0 and z[1,7]<0
    assert not signals(r,r,g,q)[:,5:].any()
    print(KEY,'synthetic PASS',flush=True)

@torch.no_grad()
def score(m,head,x,pos,values):
    assert x.shape[0]==len(pos)==len(values)
    mask=x.ne(0)
    with torch.autocast('cuda',dtype=torch.float16):
        y=m(input_ids=x,attention_mask=mask).last_hidden_state
        h=y[torch.arange(len(x),device=x.device)[:,None],pos]
        z=head(h)[:,:,:30522]
    v=z.float().log_softmax(2).gather(2,values)
    assert torch.isfinite(v).all()
    return v

def signals(plain,conditional,values,q):
    good=values[:,:,0]>0
    alternatives=values[:,:,1:]>0
    def margin(p):
        a=p[:,:,1:].masked_fill(~alternatives,-1e4)
        return p[:,:,0]-a.logsumexp(2)+alternatives.sum(2).clamp_min(1).float().log()
    def mean(a):return (a*good).sum(1)/good.sum(1).clamp_min(1)
    p=margin(plain)
    z=margin(conditional)
    delta=(conditional[:,:,0]-plain[:,:,0]).clip(-12,12)
    diff=(z-p).clip(-12,12)
    seen=(q[:,None,None,:]==values[:,:,:,None]).any(-1)&values.gt(0)
    direct=seen[:,:,0]
    other=seen[:,:,1:].any(2)
    hidden=~(direct|other)
    return torch.stack([good.sum(1).float(),mean(direct.float()),mean(other.float()),
                        mean(plain[:,:,0]),mean(p),mean(delta),mean(delta.relu()),
                        mean(diff),mean(diff.relu()),mean(delta*hidden),mean(diff*hidden),
                        mean(diff*(~hidden))],1)

@torch.no_grad()
def features(qs,ids,panel,ctx,emit):
    guard()
    torch.manual_seed(1335)
    model,head=load_original()
    model=model.cuda().eval();head=head.cuda().eval()
    assert not any(p.requires_grad for m in (model,head) for p in m.parameters())
    x,p,v=[torch.as_tensor(a,device='cuda',dtype=torch.long) for a in ctx]
    query=torch.as_tensor(qs,device='cuda',dtype=torch.long)
    a,b=np.nonzero(ctx[1][np.take_along_axis(ids,panel,1),0]>0)
    ix=panel[a,b]
    d=ids[a,ix]
    selected=np.unique(d)
    assert len(a)>0
    emit('pairs',len(d),len(selected),len(np.unique(a)))
    prior=torch.zeros((len(x),MASKS,RIVALS+1),device='cuda')
    for j in range(0,len(selected),192):
        if j%1920==0:guard()
        u=torch.as_tensor(selected[j:j+192],device='cuda',dtype=torch.long)
        prior[u]=score(model,head,x[u],p[u],v[u])
    out=np.zeros((*ids.shape,12),'f4')
    lens=np.count_nonzero(qs,axis=1)[a]+np.count_nonzero(ctx[0],axis=1)[d]-1
    order=np.argsort(lens,kind='stable')
    for j in range(0,len(d),64):
        if j%1024==0:guard()
        k=order[j:j+64]
        r=torch.as_tensor(a[k],device='cuda',dtype=torch.long)
        u=torch.as_tensor(d[k],device='cuda',dtype=torch.long)
        t=x[u]
        n=t.ne(0).sum(1)[:,None]
        size=8*((int(lens[k].max())+7)//8)
        grid=torch.arange(size,device='cuda')[None,:]
        qp=(grid-n+1).clamp(0,qs.shape[1]-1)
        both=torch.where(grid<n,t[:,grid[0].clamp_max(WIDTH-1)],query[r[:,None],qp])
        both=both.masked_fill(grid>=torch.as_tensor(lens[k],device='cuda')[:,None],0)
        if j==0:
            assert torch.equal(both.ne(0).sum(1),torch.as_tensor(lens[k],device='cuda'))
            assert (both==103).sum()==(p[u]>0).sum()
        z=score(model,head,both,p[u],v[u])
        out[a[k],ix[k]]=signals(prior[u],z,v[u],query[r]).cpu().numpy()
        if j%16384==0:emit('masked',j,len(d),torch.cuda.max_memory_allocated()//2**20)
    assert np.isfinite(out).all() and np.count_nonzero(out[:,:,0])==len(d)
    return out,dict(pairs=len(d),covered=len(np.unique(a)),titles=len(selected),maxpairs=panel.size)

def cross_save(raw,ids,y,folder,key):
    # Keep each fitted coefficient vector, including controls, as float64.
    n=len(ids)//2
    pred=np.zeros(ids.shape,np.float64)
    info=[]
    for j in (0,1):
        held=(np.arange(len(ids))<n) if j==0 else (np.arange(len(ids))>=n)
        assert not np.intersect1d(y[held],y[~held]).size
        truth=ids[~held]==y[~held,None]
        w=fit(raw[~held],truth)
        path=folder/(key+'_'+str(j)+'.npy')
        persist(path,w)
        check=np.load(path,allow_pickle=False)
        assert np.array_equal(w,check) and np.isfinite(check).all()
        pred[held]=raw[held]@check
        info.append(dict(n=int(truth.any(1).sum()),width=len(w),hash=digest(w)))
    return pred,info

def run(tag,key):
    guard()
    training_only();restrict()
    torch.set_num_threads(2)
    t0=time.monotonic()
    def emit(*args):print(key,round(time.monotonic()-t0,1),*args,flush=True)
    test()
    src=origin()
    ctx=catalog()
    emit('catalog',int((ctx[1][:,0]>0).sum()),int((ctx[1]>0).sum()))
    if tag=='check':return
    dest=EXP/(key+'.json')
    assert tag in ('0','1','2','3') and not dest.exists() and (R/key).is_dir()
    tr,h,ids=parts(tag)
    t=meta('train')
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][tr],y).size
    u=saved(tag)[0]
    v=read('window_fold',tag,tr,h,ids)
    a=base(rows,ids,u,v)
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(a)==parent['base'] and digest(ids)==parent['candidates']
    # Fixed screening function, no positive inserted and all 200 candidates stay eligible.
    panel=np.argsort(-standard(a).mean(2),axis=1,kind='stable')[:,:TOP]
    with np.load(CLEAN,allow_pickle=False) as f:q=f['x'][h].astype('i4')
    assert q.shape==(4000,384) and np.all(q[:,0]==101)
    z,proof=features(q,ids,panel,ctx,emit)
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={}
    summary={}
    controls=np.concatenate((a,z[:,:,:3]),axis=2)
    values=z[:,:,3:]
    shuffled=shuffle(values)
    extras=(None,None,shuffled,values[:,:,:2],values[:,:,2:4],values[:,:,4:6],values[:,:,6:8],values)
    truth=ids==y[:,None]
    kept=truth.any(1)
    with threadpool_limits(1,user_api='blas'):
        for k,e in zip(MODES,extras):
            guard()
            b=a if k=='text' else controls if k=='literal' else np.concatenate((controls,e),axis=2)
            pred,info=cross_save(standard(b)[order],ids[order],y[order],R/key,k)
            pred=pred[np.argsort(order)]
            assert np.isfinite(pred).all()
            nll=logsumexp(pred[kept],axis=1)-pred[truth]
            ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],1)
            hits=r10(ranks[k],y)
            if k=='text':assert hits==parent['counts']['text'] and info==parent['models']['text']
            summary[k]=dict(hits=hits,nll=float(nll.mean()),width=b.shape[2],models=info,score=digest(pred))
            emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','literal','shuffled'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    save(dest,dict(n=len(y),kept=int(kept.sum()),source=src,structure=proof,fit=digest(tr),held=digest(h),
       tag=tag,parent=sha(EXP/f'local_kernel_{tag}.json'),signals=digest(z),arms=summary))
    emit('DONE',len(summary))

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:
        tag,key=sys.argv[1:]
        assert key==KEY+'_'+tag
        run(tag,key)
