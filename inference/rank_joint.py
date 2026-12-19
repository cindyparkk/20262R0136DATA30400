from score_official import *
from devices import error
import score3, local_kernel, checked_feedback, review_feedback, review_attributes, checked_incidence
import variant_fields as vf, variant_rank as vr, shape_rank as sr, effective_neighbors as en
from threadpoolctl import threadpool_limits
from feature import pair
from stack_compare import predict_tree
from nested import digest
from train_sets import normalize as standardize
BEST='complete_repeat'
def progress(*values):
    log('join',*values)

def test_extra(test):
    # Apply the trained transforms to this split on the server only.
    u=np.empty((N,5,12),'f4')
    events=np.empty((N,5,4),'f8')
    for i,q in enumerate(test):
        for j,r in enumerate(q['reviews']):
            v=float(r['rating'])
            year=np.datetime64(int(r['timestamp']),'ms').astype('datetime64[Y]').astype(int)+1970
            h=np.log1p(float(r['helpful_vote']))
            l=np.log1p(len(r['text'].split()))
            b=float(r['verified_purchase'])
            events[i,j]=((v-4)/1.4,b,h,l)
            u[i,j]=[*(float(v==k) for k in range(1,6)),b,float(h>0),min(h,6.),year-2019,float(year>=2020),l,h-.5*l]
    assert (u[:,:,:5].sum(-1)==1).all() and np.isfinite(u).all() and np.isfinite(events).all()
    return u,events

def feedback(t,test,rows,cand,ctx):
    tr=t['idx']
    (_,years,part),mat=ctx
    held=meta('valid')['idx']
    events=review_feedback.observations(years,np.r_[tr,held])
    va=review_attributes.encode(np.r_[tr,held])
    stats=va[:len(tr)].reshape(-1,12).astype('f8')
    mu=stats.mean(0)
    sd=stats.std(0).clip(.2)
    ref=get(EXP/'condition_flow.json')['rows']['profile']
    assert digest(np.stack([mu,sd]))==ref['normalization']
    def profile(x):return ((x-mu)/sd).clip(-3.,3.).astype('f4')
    assert digest(profile(va[len(tr):]))==ref['valid']
    if test is None:
        assert np.array_equal(rows,held)
        obs=profile(va[len(tr):])
    else:
        assert np.array_equal(rows,np.arange(20000,20000+N))
        u,te=test_extra(test)
        years=np.vstack([years,u[:,:,8].astype('f8')+2019])
        events=np.vstack([events,te])
        obs=profile(u)
    assert not np.intersect1d(rows,tr).size
    with threadpool_limits(4,user_api='blas'):
        values,proof=review_feedback.panel(((None,years,part),mat),events,t,np.arange(16000),rows,cand)
    assert len(proof)==4 and all(p['overlap']==0 for p in proof)
    if test is None:
        rec=get(EXP/'feedback_flow.json')['proof'][4]
        assert digest(cand)==rec['candidates'] and digest(values)==rec['extra'] and proof==rec['partitions']
    progress('feedback_ready',len(obs))
    return values[:,:,:22].copy(),obs

class Joint(Rerank):
    def __init__(self,test=None):
        torch.set_num_threads(4)
        super().__init__(test,'cpu')
        self.report=get(EXP/'shape_rank.json')
        assert self.report['winner']==BEST and self.report['arms'][BEST]['hits']==1643
        self.main=R/'nested_tree/model.txt'
        self.tail=R/'nested_tail/model.txt'
        assert sha(self.main)==get(EXP/'nested_tree.json')['model']
        assert sha(self.tail)==get(EXP/'nested_tail_train.json')['model']
        path=R/'shape_rank/complete.pt'
        assert sha(path)==self.report['training']['complete']['model']
        state=torch.load(path,map_location='cpu',weights_only=True)
        net=vr.create('base',77)
        net.load_state_dict(state['state'],strict=True)
        self.net=net.eval().requires_grad_(False)
        assert sum(p.numel() for p in net.parameters())==189680
        self.params=[state[k] for k in ('mean','std','extra_mean','extra_std')]
        self.gram=local_kernel.context()[1]
        progress('ranker_verified')

    def extra_data(self,rows,cand):
        ctx=vf.context(progress)
        assert ctx[-1]==get(EXP/'variant_fields_0.json')['structure']
        lex=vf.collect((self.sparse('q'),*ctx[1:]),{'run':(rows,cand)},progress)['run']
        del ctx
        gc.collect()
        _,d,g=en.context()
        shape,proof=en.build((self.sparse('q'),d,g),self.train,self.fit,rows,cand,progress)
        if self.test is None:
            assert digest(lex)==self.report['checks'][-1]['extra']
            assert digest(shape)==self.report['panels'][-1]['signals']
            assert proof==self.report['panels'][-1]['blocks']
        progress('neighborhoods_checked',len(rows))
        return lex[:,:,:8].copy(),shape
    def columns(self,rows,ranks,vec,cand,rr,ce,view,tax):
        assert len(rows)==2000 and len(np.unique(rows))==len(rows)
        t=self.train
        ix=self.fit
        assert not np.intersect1d(rows,t['idx']).size
        assert ce.shape==(*cand.shape,2) and view.shape==(*cand.shape,6) and tax.shape==(*cand.shape,3)
        base,order=f.base_features(self.sparse,rows,t,ranks,cand,rr,vec)
        ids=np.take_along_axis(cand,order,axis=1)
        if self.test is None:
            assert np.array_equal(stage()['lam'],ids)
        log('base',len(rows))
        ev=f.evidence(self.sparse,rows,cand)
        terms=trial_term.features((self.word,self.docs),t,ix,rows,cand)
        years=f.year_features(self.year,self.pred,rows,cand)
        firstce=first(base,ce[:,:,0])
        lex=f.translation_features(self.translation,self.word,rows,cand)
        hub=compare(cand,base)
        agree=f.consistency(self.single,self.word,self.docs,t,ix,rows,cand)
        views=f.view_features(view)
        secondce=block(ce[:,:,1],ce[:,:,0])
        cat=pack(tax)
        blocks=[base,ev,terms,years,firstce,lex,hub,agree,views,secondce,cat]
        assert [v.shape[-1] for v in blocks]==[126,40,28,18,15,16,24,34,23,11,29]
        x=np.concatenate(blocks,axis=2)
        assert x.shape==(len(cand),200,364) and x.dtype==np.float32 and np.isfinite(x).all()
        side,flags=term_fields.block((self.word,self.docs),t,ix,rows,cand,base)
        return x,order,side,flags

    def panels(self,rows,cand,view):
        raw=np.empty((*cand.shape,5,3),'f4')
        for j,field in enumerate(('doc','title')):
            doc=self.sparse(field)
            for k in range(5):
                raw[:,:,k,j]=pair(self.sparse('single'),doc,5*rows+k,cand)[:,:,0]
        raw[:,:,:,2]=view[:,:,1:]
        graph=np.empty((*cand.shape,200),'f2')
        with threadpool_limits(1,user_api='blas'):
            for i,c in enumerate(cand):
                if i%256==0:guard()
                d=self.gram[c]
                graph[i]=local_kernel.ridge((d@d.T).toarray())
        if self.test is None:
            rec=get(EXP/'review_flow.json')['proof'][-1]
            assert digest(raw)==rec['kept']
        return raw,graph

    @torch.no_grad()
    def finish_score(self,x,order,terms,flags,ce,raw,graph,attributes,obs,cand,lex,shape):
        z=ce[:,:,2].copy()
        side=block(z,x[:,:,212])
        assert side.shape==(*cand.shape,11)
        extra=np.concatenate((side,attributes),axis=2)
        assert extra.shape==(*cand.shape,33) and np.isfinite(extra).all()
        extra=sr.append(np.concatenate([extra,lex],axis=2),shape,'complete')
        assert extra.shape==(*cand.shape,77)
        links=checked_incidence.counted(terms)
        tree=predict_tree(self.main,x,order)+predict_tree(self.tail,x,order)
        mu,sd,em,es=self.params
        branch=[]
        for j in range(0,len(x),32):
            if j%256==0:guard()
            sl=slice(j,j+32)
            def tensor(v):return torch.from_numpy(v[sl])
            def vec(v,mean,std):return standardize(tensor(v),mean,std).half().float()
            args=(vec(x[:,:,:335],mu,sd),tensor(terms).half().float(),tensor(flags),tensor(graph).float(),
                tensor(raw),vec(extra,em,es),tensor(obs))
            branch.append(self.net(*args,tensor(links)).numpy())
        base=norm(np.take_along_axis(np.concatenate(branch),order,1))
        scores=.5*(norm(tree)+base)
        assert np.isfinite(scores).all()
        ids=np.take_along_axis(cand,order,1)
        def sort(a):return np.take_along_axis(ids,np.argsort(-a,axis=1,kind='stable'),axis=1)
        result=sort(scores)
        check(result)
        if self.test is None:
            return result,scores,sort(tree),sort(base),tree,base
        return result[:,:10],scores
