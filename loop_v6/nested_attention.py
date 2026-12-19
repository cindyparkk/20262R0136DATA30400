"""Train the fixed architecture with nested first-encoder scores and unchanged second channel."""
from safe import *
import socket,gc
from aligned_attention import prepare,sources,parts,swap,digest,root
from aligned_fit import torch,stats,pack,predict,reload,claim
from cross_features import train,serving,BASE
from matched_stack import top,verify
from stack_compare import first,block,norm,predict_tree
from nested_adapter import saved
from nested_compare import trees
from evaluate import paired

KEY='nested_attention'
def sources_used():
    return {k:sha(ROOT/(k+'.py')) for k in (KEY,'nested_adapter','nested_tree','nested_compare','cross_features',
                 'aligned_attention','aligned_fit','fields_fit','panel_data','stack_compare')}

def collect(tag,y,old,start):
    guard()
    t=meta('train')
    tr,h,ids=parts(tag)
    raw,proof=saved(tag)
    assert len(tr)==12000 and len(h)==4000 and not np.intersect1d(t['target'][tr],t['target'][h]).size
    assert digest(tr)==proof['split']['fit'] and digest(h)==proof['split']['held'] and digest(ids)==proof['split']['candidates']
    m=ids==t['target'][h,None]
    keep=m.any(1)
    n=int(keep.sum())
    sl=slice(start,start+n)
    assert np.array_equal(m[keep].argmax(1),y[sl])
    for k,a in zip(['strict','window_fold'],old[2:]):
        assert np.array_equal(a[sl],np.load(D/f'{k}_{tag}.npy')[keep])
    return raw[keep],dict(n=n,tag=tag,source=sha(EXP/f'nested_adapter_{tag}.json'),data=digest(raw[keep]))

def test():
    guard()
    t=meta('train')
    _,h,ids=parts('0')
    m=ids==t['target'][h,None]
    keep=m.any(1)
    old=[None,None]+[np.load(D/f'{k}_0.npy')[keep].astype('f4') for k in ('strict','window_fold')]
    raw,info=collect('0',m[keep].argmax(1),old,0)
    rng=np.random.default_rng(47)
    x=rng.standard_normal((269,200,335),dtype='f4')
    a,b,c=old[2][:269],old[3][:269],raw[:269]
    swap(x,a,b)
    ref=x.copy()
    swap(x,c,b,(a,b))
    assert not np.array_equal(x,ref)
    swap(x,a,b,(c,b))
    assert np.array_equal(ref,x)
    assert sources()==get(R/'aligned_fit/provenance.json')
    print(KEY,'input mapping and reversible change PASS',info['n'])

def validation(data,ref):
    guard()
    ids,rev,base,old=serving(data,ref)
    _,_,_,order,_,_,_,_=data
    z=np.take_along_axis(saved('valid')[0],np.argsort(order,axis=1),1)
    new=rev.copy()
    new[:,:,212:227]=first(rev,z)
    new[:,:,324:335]=block(rev[:,:,324],z)
    cat=root.extra(root.prepare(),meta('train'),np.arange(16000),meta('valid')['idx'],stage()['cand'])
    arms={'reverse':rev,'adapter':new}
    paths=trees(True)
    raw={}
    prior=get(EXP/'nested_compare_early.json')
    assert prior['raw']==sha(EXP/'nested_adapter_valid.json') and prior['source']==sha(ROOT/'nested_compare.py')
    for code,x in arms.items():
        combined=np.concatenate((x,cat),axis=2)
        before=prior['arms']['old_'+code]
        assert digest(combined)==before['features']
        for branch,p in paths.items():
            a=predict_tree(p,combined,order)
            raw[(branch,code)]=a
            if branch=='old' and code=='reverse':assert np.array_equal(a,old)
    assert digest(base)==prior['arms']['old_reverse']['deep']
    verify(BASE,.5*(norm(old)+base),ids)
    return ids,arms,raw

def main():
    guard()
    key=sys.argv[1]
    assert key in (KEY,KEY+'_retry')
    out=R/key
    assert not (EXP/(KEY+'.json')).exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    def wait_for(p,seconds):
        end=time.monotonic()+seconds
        while not p.is_file():
            guard()
            if time.monotonic()>end:raise SystemExit('prerequisite wait expired')
            time.sleep(5)
    data,old,ref,origin=prepare()
    assert origin==sources()==get(R/'aligned_fit/provenance.json')
    x,y,v,order,s,f,sv,fv=data
    assert len(y)==15230 and np.array_equal(x[:,:,212],old[0]) and np.array_equal(x[:,:,324],old[1])
    now=[];proof=[];start_row=0
    for tag in '0123':
        wait_for(EXP/f'nested_adapter_{tag}.json',1500)
        new,info=collect(tag,y,old,start_row)
        now.append(new);proof.append(info)
        start_row+=len(new)
        emit('OOF',tag,start_row)
    zn=np.concatenate(now)
    assert len(zn)==start_row==len(x)
    del now
    emit('waiting for tree')
    wait_for(EXP/'nested_tree.json',1900)
    ids,valid,trees_raw=validation(data,ref)
    emit('ready',len(y),len(ids))
    (out/'ready').touch()
    wait_for(out/'device.json',2200)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    prior=get(EXP/'nested_compare_early.json')['arms']
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    deep={};signatures={}
    for mode in ('frozen','nested'):
        guard()
        if mode=='frozen':
            model,mu,sd=reload(R/'trial_dualce_deep/model.pt')
            assert sha(R/'trial_dualce_deep/model.pt')==get(EXP/'nested_compare_early.json')['attention']
            mean,std=stats(x)
            assert torch.equal(mean,mu) and torch.equal(std,sd)
        else:
            swap(x,zn,old[3],old[:2])
            assert np.array_equal(x[:,:,212],zn) and np.array_equal(x[:,:,324],old[3])
            mean,std=stats(x)
            packed=pack(x,s,f,mean,std)
            model,hist=train('control',packed,target,emit)
            del packed
            guard()
            file=out/'model.pt'
            with file.open('xb') as fp:torch.save(dict(state=model.state_dict(),mean=mean,std=std),fp)
            restored,mu,sd=reload(file)
            assert torch.equal(mean,mu) and torch.equal(std,sd)
        for enc,a in valid.items():
            test_data=pack(a,sv,fv,mean,std)
            r=predict(model,test_data,order)
            if mode=='frozen':assert digest(norm(r))==prior['old_'+enc]['deep']
            else:assert np.array_equal(r,predict(restored,test_data,order))
            deep[mode,enc]=norm(r)
            del test_data
        del model
        torch.cuda.empty_cache()
    mixes={};ranks={}
    for (branch,enc),a in trees_raw.items():
        for mode in ('frozen','nested'):
            k=branch+'_'+enc+'_'+mode
            mixes[k]=.5*(norm(a)+deep[mode,enc])
            ranks[k]=top(mixes[k],ids)
            if branch=='old' and mode=='frozen':assert digest(mixes[k])==prior['old_'+enc]['scores']
    gold=meta('valid')['target']
    records={}
    for k,r in ranks.items():
        branch,enc,mode=k.split('_')
        a=deep[mode,enc]
        item=dict(scores=digest(mixes[k]),deep=digest(a),hits=r10(r,gold),tree_hits=r10(top(trees_raw[branch,enc],ids),gold),
             deep_hits=r10(top(a,ids),gold),vs_control=paired(r,ranks[branch+'_'+enc+'_frozen'],gold),
             vs_reverse=paired(r,ranks['old_reverse_frozen'],gold))
        emit(k,item['hits'],item['deep_hits'])
        records[k]=item
    assert origin==sources()
    save(EXP/(KEY+'.json'),dict(source=sources_used(),training=proof,parent=sha(EXP/'nested_tree.json'),
         estimate=sha(EXP/'nested_compare_early.json'),input=sha(R/'aligned_fit/provenance.json'),history=hist,
         model=sha(file),n=len(gold),kept=len(y),run=key,host=socket.gethostname().split('.')[0],arms=records))
    emit('DONE',len(records))
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:main()
