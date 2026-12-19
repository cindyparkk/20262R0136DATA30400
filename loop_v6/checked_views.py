"""Reconstruct both the review-weighting and the whitened-catalog pilots."""
from safe import *
from joint_tail import load_inputs,trees,anchor,first,block,predict_tree,term_fields,digest,saved
from kernel_flow import pack,replay,network,norm,torch,top,paired,panel,context,threadpool_limits,graphs,ridge
from review_match import dictionaries,gather,pair,sparse
from trial_views import read as views
import review_flow,review_graph,latent_flow
import gc
KEY='trial_checked_views_gated_once'
REF='trial_checked_grid_repeat_hierarchy'
ARM='gated_once'

def frames(emit):
    guard()
    _,compare,_,tails=load_inputs()
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(ids,stage()['lam']) and np.array_equal(cand,stage()['cand'])
    assert np.array_equal(rows,meta('valid')['idx']) and not np.intersect1d(t['target'],meta('valid')['target']).size
    inv=np.argsort(order,1)
    assert np.array_equal(np.take_along_axis(ids,inv,1),cand)
    f,g=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    path=D/'rotation_repeat.npy'
    prior=get(EXP/'rotation_repeat_stack.json')
    assert prior['cache']==sha(path) and prior['parent']==sha(EXP/'rotation_repeat.json')
    repeat=np.load(path).astype('f4')
    assert digest(repeat)==prior['inputs']==get(EXP/'rotation_repeat.json')['tested']['scores']
    result={}
    for name,s in [('once',saved('valid')[0]),('repeat',repeat)]:
        guard()
        z=np.take_along_axis(s,inv,1)
        a=x.copy()
        a[:,:,212:227]=first(x,z)
        a[:,:,324:335]=block(x[:,:,324],z)
        assert digest(a)==(compare['arms']['new_adapter']['features'] if name=='once' else prior['features'])
        raw=predict_tree(trees(True)['new'],a,order)+predict_tree(tails['new'],a,order)
        ref=get(EXP/'kernel_flow.json')['arms']['full_tail'] if name=='once' else prior['kernel']['tail']
        assert digest(raw)==ref['tree']
        result[name]=(a[:,:,:335].copy(),raw)
        emit('tree',name)
    return result,ids,order,f,g

def generated(emit):
    ctx=context()
    a,b=panel(ctx,'valid',emit=emit)
    raw,notes=gather(dictionaries(),'valid')
    rec=get(EXP/'review_flow.json')['proof'][-1]
    assert rec==dict(kernel=b,inputs=notes,kept=digest(raw))
    assert rec['kernel']==get(EXP/'kernel_flow.json')['proof'][-1]
    return a[1].copy(),raw

def independent(ids,order,emit):
    guard()
    # Reconstruct candidate order by sorting ids rather than sorting by the stored
    # ranker permutation. Verify the result before computing any features.
    cand=stage()['cand']
    idx=np.take_along_axis(np.argsort(ids,1),np.argsort(np.argsort(cand,1),1),axis=1)
    assert np.array_equal(np.take_along_axis(ids,idx,1),cand) and np.array_equal(idx,np.argsort(order,1))
    single=sparse('single')
    rows=meta('valid')['idx']
    raw=np.empty((2000,200,5,3),'f4')
    val,stamp=views('valid',ids)
    assert stamp['trained']==digest(np.arange(16000,dtype='i4'))
    for j,field in enumerate(('doc','title')):
        guard()
        doc=sparse(field)
        for i in range(5):
            raw[:,:,i,j]=pair(single,doc,rows*5+i,cand)[:,:,0]
    raw[:,:,:,2]=val[np.arange(len(idx))[:,None],idx,1:]
    assert digest(raw)==get(EXP/'review_flow.json')['proof'][-1]['kept']
    q,d=context()
    graph=np.empty((2000,200,200),'f2')
    with threadpool_limits(1,user_api='blas'):
        for i,c in enumerate(cand):
            if i%128==0:guard()
            if i%1000==0:emit('graph',i)
            r=rows[i]
            gram,_=graphs(d[c],q.indices[q.indptr[r]:q.indptr[r+1]])
            graph[i]=ridge(gram)
    return graph,raw

def build(name,mode,report):
    p=R/name/(mode+'.pt')
    model=report['training'][mode]
    assert mode in report['saved'] and sha(p)==model['model']
    params=torch.load(p,map_location='cpu',weights_only=True)
    net=review_graph.network(mode).cuda() if name=='review_flow' else network(mode)
    net.load_state_dict(params['state'],strict=True)
    net.eval()
    assert sum(v.numel() for v in net.parameters())==model['parameters']
    return net,params

@torch.no_grad()
def reconstruction(mode,emit):
    guard()
    assert torch.cuda.device_count()==1 and mode in ('register','verify')
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    report=get(EXP/'review_flow.json')
    latent=get(EXP/'latent_flow.json')
    assert report['source']==review_flow.provenance() and latent['source']==latent_flow.provenance()
    data,ids,order,f,g=frames(emit)
    gc.collect()
    edges,raw=generated(emit) if mode=='register' else independent(ids,order,emit)
    a,tree=data['once']
    net,params=build('review_flow','gated',report)
    x,t,u=pack(a,f,g,params['mean'].cuda(),params['std'].cuda())
    inputs=(x,t,u,torch.from_numpy(edges).cuda(),torch.from_numpy(raw).cuda())
    if mode=='register':
        d=review_graph.replay(net,inputs,order)
    else:
        scores=[]
        for j in range(0,len(ids),32):
            if j%256==0:guard()
            b,w,s,h,v=[item[j:j+32] for item in inputs]
            scores.append(net(b.float(),w.float(),s,h.float(),v.float()).cpu().numpy())
        z=np.concatenate(scores)
        d=norm(z[np.arange(len(ids))[:,None],order])
    score=.5*(norm(tree)+d)
    ref=report['arms'][ARM]
    assert digest(d)==ref['deep'] and digest(score)==ref['scores'] and digest(tree)==ref['tree']
    assert ref['hits']==1621 and ref['tree_hits']==1594 and ref['deep_hits']==1604
    emit('review replay',score.size)
    if mode=='register':
        guard()
        del inputs,net,params,x,t,u,edges,raw
        mats,proof=latent_flow.panel(context(),'valid',emit=emit)
        assert proof==latent['proof'][-1]
        a,tree=data['repeat']
        for m in ('white','dense','joint'):
            guard()
            net,params=build('latent_flow',m,latent)
            packed=pack(a,f,g,params['mean'].cuda(),params['std'].cuda())
            mat=torch.from_numpy(mats[latent_flow.MODES.index(m)]).cuda()
            d=replay(net,(*packed,mat),order)
            z=.5*(norm(tree)+d)
            control=latent['arms'][m+'_repeat']
            assert digest(tree)==control['tree'] and digest(d)==control['deep'] and digest(z)==control['scores']
            assert r10(top(z,ids),meta('valid')['target'])==control['hits']
            emit('latent replay',m,control['hits'])
            del packed,mat,net,params
    return score,ids,ref

def run(file):
    guard()
    mode=sys.argv[1]
    assert file.stem==KEY and file.resolve()==ROOT/(KEY+'.py') and sys.argv[2]==('verify_'+KEY if mode=='verify' else KEY)
    paths=[D/f'{KEY}_{k}.npy' for k in ('scores','ids','top10')]
    dest=EXP/(KEY+'.json')
    card=ROOT/'cards'/(KEY+'.json')
    assert all(p.exists()==(mode=='verify') for p in [*paths,dest,card])
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    def emit(*a):print(KEY,*a,flush=True)
    z,ids,stats=reconstruction(mode,emit)
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy'))) and np.isfinite(z).all()
    y=meta('valid')['target']
    result=top(z,ids)
    change=paired(result,np.load(D/(REF+'_top10.npy')),y)
    assert change==stats['vs_best'] and r10(result,y)==stats['hits']
    item=get(ROOT/'cards'/(REF+'.json'))
    assert item['hits']==1618 and item['reviewed'] and item['training_data']=='train_only'
    item.update(key=KEY,hits=stats['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
                sources=sorted(set(item['sources']+review_flow.sources()['papers'])),
                hypothesis='Can a learned reliability weight for each review improve contextual ranking?')
    guard()
    if mode=='register':
        assert get(EXP/'status.json')['best']['key']==REF
        persist(paths[0],z)
        persist(paths[2],result)
        os.link(D/(REF+'_ids.npy'),paths[1])
    for p,a in zip(paths,(z,ids,result)):assert np.array_equal(np.load(p),a)
    summary=dict(n=len(y),hits=stats['hits'],tree_hits=stats['tree_hits'],control=sha(EXP/(REF+'.json')),
        scores=digest(z),dependencies=sha(EXP/'review_flow.json'),parent='review_flow',arm=ARM,paired=change,
        source=sha(Path(__file__)),flow=sha(ROOT/'review_flow.py'),latent=sha(EXP/'latent_flow.json'),sha=sha(paths[0]))
    if mode=='register':
        save(dest,summary)
        save(card,item)
    else:
        assert get(dest)==summary and get(card)==item
        stamp=EXP/('verify_'+KEY+'.json')
        proof=dict(pairs=z.size,equal=True,sha=summary['sha'],scores=digest(z))
        if stamp.exists():assert get(stamp)==proof
        else:save(stamp,proof)
    emit('DONE',mode,summary['hits'],change)
