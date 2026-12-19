"""Cross-fitting interventions. Only training features change, never validation features."""
from safe import *
from first_swap import first
from window_shift import block
from nested import digest
from view_dual import parts
from evaluate import paired
import trial_taxjoint as base

ARMS={'cascaded':('strict',),'windowed':('window_fold',),'realigned':('strict','window_fold')}

def read(k,tag,fit,held,cand):
    guard()
    assert tag in '0123' and len(tag)==1
    assert k in ('strict','window_fold')
    name=k+'_'+tag
    a=get(EXP/(name+'.json'))
    t=meta('train')
    assert a['tag']==tag and a['held']==digest(held) and a['candidates']==digest(cand)
    assert a['training']==len(fit)==12000 and a['n']==len(held)==4000 and a['pairs']==cand.size
    assert not np.intersect1d(t['target'][fit],t['target'][held]).size
    p=D/(name+'.npy')
    assert sha(p)==a['sha']
    z=np.load(p).astype('float32')
    assert np.isfinite(z).all() and z.shape==cand.shape
    if k=='strict':
        from strict_cascade import configuration,fetch,summary
        assert a['fit']==digest(fit) and a['source']==configuration() and a['world']==8
        assert a['selection']==get(EXP/'strict_select.json')['splits'][tag]['proof']
        assert a['selection']['training']==11999 and a['selection']['evaluation']==12000
        tr,ev,c,_,_,orders=fetch(tag)
        assert np.array_equal(tr,fit) and np.array_equal(ev,held) and np.array_equal(c,cand)
        assert [s['order'] for s in a['dual']]==list(map(digest,orders))
        assert [len(a[b]) for b in ['dual','full','upper']]==[3,2,1]
        assert all(a[m][-1]['skips']<20 for m in ['dual','full','upper'])
        r=summary(tag,cand,z)
        assert all(a[n]==v for n,v in r.items())
    else:
        from window_fold import sources,dataset,stats
        assert k=='window_fold' and a['source']==sources() and a['fit']==digest(t['idx'][fit])
        idx,gold,q,h,ids,original,prior=dataset(tag)
        assert np.array_equal(h,held) and np.array_equal(ids,cand) and np.array_equal(idx,t['idx'][fit])
        assert a['negative_sha']==prior['negative_sha'] and a['prior']==prior['sha']
        assert len(a['history'])==3 and 0<a['changed']<a['pairs']
        y=t['target'][held]
        hit,u=stats(ids,z,y)
        old,v=stats(ids,original,y)
        assert a['old']==old and hit==a['hits'] and a['vs_prior']==paired(u,v,y)
        assert hit==a['baseline']+a['vs_same']['won']-a['vs_same']['lost']
        if a['repeated_diff']==0:
            assert a['control']==digest(original) and a['vs_same']==a['vs_prior']
    return z

def dependencies(mode):
    guard()
    files={k+'_'+tag:sha(EXP/(k+'_'+tag+'.json')) for k in ARMS[mode] for tag in '0123'}
    return dict(source=sha(Path(__file__)),mode=mode,files=files)

def prepare():
    return base.prepare()

def valid(t,fit,rows,cand,x):
    assert len(fit)==16000 and np.array_equal(rows,meta('valid')['idx'])
    assert x.shape==(*cand.shape,364)
    return x

def refresh(extra,initial,z,w):
    assert extra.shape==(len(z),200,198) and w.shape==z.shape
    for j in range(0,len(z),256):
        guard()
        ix=slice(j,j+256)
        x=extra[ix]
        v=initial[ix]
        one=x[:,:,46].copy()
        two=x[:,:,158].copy()
        assert np.array_equal(first(v,one),x[:,:,46:61])
        assert np.array_equal(block(two,one),x[:,:,158:169])
        x[:,:,46:61]=first(v,z[ix])
        x[:,:,158:169]=block(w[ix],z[ix])
    assert np.array_equal(extra[:,:,46],z) and np.array_equal(extra[:,:,158],w)
    return extra

def features(mode,ctx,t,fit,rows,cand):
    guard()
    folds=np.load(V1/'cache/folds.npy')
    g=int(np.setdiff1d(np.arange(4),np.unique(folds[fit])).item())
    tr,held,ids=parts(str(g))
    assert np.array_equal(tr,fit) and np.array_equal(rows,t['idx'][held]) and np.array_equal(cand,ids)
    x=base.features(ctx,t,fit,rows,cand)
    z=x[:,:,46].copy();w=x[:,:,158].copy()
    if 'strict' in ARMS[mode]:z=read('strict',str(g),tr,held,ids)
    if 'window_fold' in ARMS[mode]:w=read('window_fold',str(g),tr,held,ids)
    initial=np.load(V1/'cache'/f'fold{g}_features.npy',mmap_mode='r')
    return refresh(x,initial,z,w)

def audit(k):
    assert k in ('strict','window_fold')
    counted=np.zeros(16000,np.int8)
    hits=0;before=0;wins=0;lost=0
    for tag in '0123':
        f,h,ids=parts(tag)
        read(k,tag,f,h,ids)
        counted[h]+=1
        rec=get(EXP/(k+'_'+tag+'.json'))
        hits+=rec['hits']
        before+=rec['near' if k=='strict' else 'baseline']
        changes=rec['vs_near' if k=='strict' else 'vs_same']
        wins+=changes['won']
        lost+=changes['lost']
    assert np.all(counted==1) and hits-before==wins-lost
    print(k,'OOF validated',len(counted),hits,before,wins,lost,flush=True)

def test():
    from trial_ce_oof import load_block
    from trial_relation import load
    guard()
    rnd=np.random.default_rng(912)
    for tag in '0123':
        f,h,c=parts(tag)
        raw=np.load(V1/'cache'/f'fold{tag}_features.npy',mmap_mode='r')[:315]
        one=load_block(tag,c)[:315]
        two=load(tag,c)[0][:315]
        x=rnd.normal(size=(*one.shape,198)).astype('float32')
        x[:,:,46:61]=first(raw,one)
        x[:,:,158:169]=block(two,one)
        assert np.array_equal(x,refresh(x.copy(),raw,one,two))
        z=rnd.normal(size=one.shape).astype('float32')
        w=rnd.normal(size=two.shape).astype('float32')
        for left,right in [(z,two),(one,w),(z,w)]:
            y=refresh(x.copy(),raw,left,right)
            mask=np.ones(198,bool)
            mask[46:61]=mask[158:169]=False
            assert np.array_equal(x[:,:,mask],y[:,:,mask])
            if right is two:assert np.array_equal(x[:,:,158:164],y[:,:,158:164])
            if left is one:assert np.array_equal(x[:,:,:158],y[:,:,:158])
    print('4 folds passed unchanged logits and both independent interventions')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:audit(sys.argv[1])
