"""Evaluate a two-by-two OOF-tree / inference-encoder experiment on fixed candidates."""
from safe import *
from stack_compare import anchor,first,block,predict_tree,term_fields,to_device,predict,torch,norm,digest
from matched_stack import top,verify
from screen_stack import REF,TREE,ATTN
from aligned_fit import reload
from reverse_eval import read
from evaluate import paired

def trees(full):
    path=R/TREE/'model.txt'
    assert sha(path)==get(EXP/'aligned_audit.json')['sha']==get(EXP/(TREE+'.json'))['model']
    paths={'old':path}
    if full:
        from nested_tree import KEY,sources
        p=get(EXP/(KEY+'.json'))
        assert p['source']==sources() and p['control']==sha(EXP/'aligned_audit.json')
        assert p['model']==sha(R/KEY/'model.txt') and p['params']==sha(EXP/'consensus_fit.json')
        assert p['training']==16000 and p['kept']==15230 and len(p['folds'])==4
        for g,note in enumerate(p['folds']):
            assert note['tag']==str(g) and note['first']==sha(EXP/f'nested_adapter_{g}.json')
            assert note['second']==sha(EXP/f'window_fold_{g}.json')
        paths['new']=R/KEY/'model.txt'
    return paths

def compare(full):
    from nested_adapter import saved
    paths=trees(full)
    changed,meta_new=saved('valid')
    base=read('reverse')[0]
    t,fit,rows,cand,ids,order,x,frozen,_=anchor(False)
    rev=np.argsort(order,1)
    assert np.array_equal(ids,stage()['lam']) and np.array_equal(np.take_along_axis(ids,rev,1),cand)
    assert meta_new['split']['candidates']==digest(ids)
    net,mu,sd=reload(R/ATTN/'model.pt')
    f,b=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    side=torch.from_numpy(f).cuda().half(),torch.from_numpy(b).cuda()
    def attention(a):
        q=to_device(a[:,:,:335].copy(),mu,sd)
        return norm(predict(net,(q,*side),order))
    assert np.array_equal(attention(x),frozen)
    assert x.shape==(*ids.shape,364)
    original=predict_tree(paths['old'],x,order)
    verify(TREE,.5*(norm(original)+frozen),ids)
    report={};scores={};tops={}
    for name,z in [('reverse',base),('adapter',changed)]:
        guard()
        assert z.shape==ids.shape and z.dtype==np.float32 and np.isfinite(z).all()
        m=np.take_along_axis(z,rev,1)
        a=x.copy()
        a[:,:,212:227]=first(x,m)
        a[:,:,324:335]=block(x[:,:,324],m)
        assert np.array_equal(a[:,:,212],m) and np.array_equal(a[:,:,324],x[:,:,324])
        att=attention(a)
        for branch,p in paths.items():
            code=branch+'_'+name
            tree=predict_tree(p,a,order)
            mix=.5*(norm(tree)+att)
            if code=='old_reverse':
                check=verify(REF,mix,ids)
                assert check['scores']==digest(mix)
                assert digest(att)==get(EXP/'refreshed_cross.json')['reverse']['deep']
            scores[code]=mix
            tops[code]=top(mix,ids)
            y=meta('valid')['target']
            report[code]=dict(n=len(y),pairs=mix.size,inputs=digest(z),features=digest(a),
                tree=sha(p),deep=digest(att),scores=digest(mix),hits=r10(tops[code],y),
                tree_hits=r10(top(tree,ids),y),deep_hits=r10(top(att,ids),y),standalone=r10(top(z,ids),y))
    for code,info in report.items():
        info['vs_reverse']=paired(tops[code],tops['old_reverse'],y)
        info['vs_frozen_tree']=paired(tops[code],tops['old_'+code.split('_')[1]],y)
        info['vs_frozen_ce']=paired(tops[code],tops[code.split('_')[0]+'_reverse'],y)
    assert report['old_reverse']['hits']==1599 and report['old_adapter']['standalone']==meta_new['metrics']['hits']
    record=dict(arms=report,source=sha(Path(__file__)),control=sha(EXP/(REF+'.json')),
                raw=sha(EXP/'nested_adapter_valid.json'),attention=sha(R/ATTN/'model.pt'),
                tree=sha(EXP/'nested_tree.json') if full else None)
    return record,scores,ids

def main():
    guard()
    mode,key=sys.argv[1:]
    assert mode in ('early','full','repeat') and key=='nested_compare_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and torch.cuda.device_count()==1
    torch.cuda.set_device(0);torch.set_num_threads(2)
    data,scores,ids=compare(mode!='early')
    if mode=='repeat':assert get(EXP/'nested_compare_full.json')==data
    if mode!='early' and (EXP/'nested_compare_early.json').exists():
        early=get(EXP/'nested_compare_early.json')
        assert all(data['arms'][k]==v for k,v in early['arms'].items())
    for name,stats in data['arms'].items():
        print(key,name,stats['hits'],stats['tree_hits'],stats['deep_hits'],stats['vs_reverse'],flush=True)
    save(dest,data)
    print(key,'DONE',len(data['arms']),flush=True)
if __name__=='__main__':main()
