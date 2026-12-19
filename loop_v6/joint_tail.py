"""Verify all eight nested combinations and measure the effect of continued tree fitting."""
from safe import *
from nested_attention import sources_used
from nested_compare import trees,anchor,predict_tree,term_fields,to_device,predict,torch,norm
from nested_compare import top,verify,ATTN,reload,read,first,block,digest
from nested_adapter import saved
from nested_tail import check_tree,code,PRIOR,params
from evaluate import paired

KEY='joint_tail'
def load_inputs():
    guard()
    check_tree()
    a=get(EXP/'nested_attention.json')
    assert a['source']==sources_used() and a['parent']==sha(EXP/'nested_tree.json')
    assert a['input']==sha(R/'aligned_fit/provenance.json') and a['kept']==15230
    assert a['estimate']==sha(EXP/'nested_compare_early.json')
    assert len(a['training'])==4 and a['n']==2000
    for j,row in enumerate(a['training']):
        assert row['tag']==str(j) and row['source']==sha(EXP/f'nested_adapter_{j}.json')
    b=get(EXP/'nested_compare_full.json')
    assert b['tree']==a['parent'] and b['raw']==sha(EXP/'nested_adapter_valid.json')
    assert b['source']==sha(ROOT/'nested_compare.py')
    models={'frozen':R/ATTN/'model.pt','nested':R/a['run']/'model.pt'}
    assert sha(models['frozen'])==b['attention'] and sha(models['nested'])==a['model']
    tails={'old':R/PRIOR/'model.txt','new':R/'nested_tail/model.txt'}
    more=get(EXP/'nested_tail_train.json')
    assert more['source']==code() and more['params']==params() and more['initial']==a['parent']
    assert more['prior']==sha(EXP/(PRIOR+'.json')) and more['model']==sha(tails['new'])
    assert sha(tails['old'])==get(EXP/(PRIOR+'.json'))['model']
    return a,b,models,tails

def evaluate():
    a,b,models,tails=load_inputs()
    paths=trees(True)
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(ids,stage()['lam']) and np.array_equal(rows,meta('valid')['idx'])
    assert not np.intersect1d(t['target'],meta('valid')['target']).size
    inv=np.argsort(order,axis=1)
    assert np.array_equal(np.take_along_axis(ids,inv,axis=1),cand)
    f,g=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    side=torch.from_numpy(f).cuda().half(),torch.from_numpy(g).cuda()
    states={k:reload(p) for k,p in models.items()}
    original={};values={};att={};boost={}
    for enc,raw in [('reverse',read('reverse')[0]),('adapter',saved('valid')[0])]:
        guard()
        inp=x.copy()
        z=np.take_along_axis(raw,inv,axis=1)
        inp[:,:,212:227]=first(x,z)
        inp[:,:,324:335]=block(x[:,:,324],z)
        for style,(net,mu,sd) in states.items():
            view=to_device(inp[:,:,:335].copy(),mu,sd)
            att[enc,style]=norm(predict(net,(view,*side),order))
        for family,path in paths.items():
            guard()
            name=family+'_'+enc
            base=b['arms'][name]
            assert base['features']==digest(inp) and base['inputs']==digest(raw)
            tree=predict_tree(path,inp,order)
            more=tree+predict_tree(tails[family],inp,order)
            boost[name]=more
            for style in states:
                k=name+'_'+style
                deep=att[enc,style]
                prev=.5*(norm(tree)+deep)
                assert digest(prev)==a['arms'][k]['scores'] and digest(deep)==a['arms'][k]['deep']
                if style=='frozen':assert digest(prev)==base['scores']
                original[k]=top(prev,ids)
                values[k]=.5*(norm(more)+deep)
            print(KEY,'replayed',name,flush=True)
    ref='old_reverse_frozen'
    verify(PRIOR,values[ref],ids)
    gold=meta('valid')['target']
    ranks={k:top(v,ids) for k,v in values.items()}
    out={}
    for k,r in ranks.items():
        name,style=k.rsplit('_',1)
        enc=name.split('_')[1]
        assert r10(original[k],gold)==a['arms'][k]['hits']
        out[k]=dict(hits=r10(r,gold),tree_hits=r10(top(boost[name],ids),gold),
            deep_hits=r10(top(att[enc,style],ids),gold),scores=digest(values[k]),tree=digest(boost[name]),
            deep=digest(att[enc,style]),vs_best=paired(r,ranks[ref],gold),vs_before=paired(r,original[k],gold),
            vs_frozen=paired(r,ranks[name+'_frozen'],gold))
        print(KEY,k,out[k]['hits'],out[k]['tree_hits'],flush=True)
    assert out[ref]['hits']==1602 and len(out)==8
    return dict(n=len(gold),pairs=ids.size,source=sha(Path(__file__)),arms=out,parents={
        n:sha(EXP/(n+'.json')) for n in ('nested_tail_train','nested_attention','nested_compare_full',PRIOR)}),values,ids

def check(report):
    p=get(EXP/'nested_tail.json')
    assert p['parent']==report['parents']['nested_tail_train'] and p['base']==report['parents']['nested_compare_full']
    for name,row in p['arms'].items():
        other=report['arms'][name+'_frozen']
        assert all(row[q]==other[q] for q in ['scores','deep','tree','tree_hits','hits','vs_best'])
        assert row['vs_first']==other['vs_before']

def main():
    guard()
    if sys.argv[1:]==['test']:
        a=get(EXP/(KEY+'.json'))
        check(a)
        print(KEY,'independent four arms PASS')
        return
    mode,key=sys.argv[1:]
    assert mode in ('valid','repeat') and key==KEY+'_'+mode and torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    report,_,_=evaluate()
    dest=EXP/(KEY+'.json')
    if mode=='valid':
        assert not dest.exists()
        save(dest,report)
    else:
        assert get(dest)==report
        check(report)
        assert not (EXP/(key+'.json')).exists()
        save(EXP/(key+'.json'),dict(parent=sha(dest),equal=True,verified_arms=8))
    print(KEY,'DONE',mode,flush=True)
if __name__=='__main__':main()
