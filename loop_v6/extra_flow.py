"""Check the incremental value of a third cross-fitted score in the review ranker."""
from safe import *
import bank_channels as channel
import bank_flow
from conditional_bank import digest,parts,read,saved,training_only,restrict
from complement_audit import restore
from window_shift import block

KEY='extra_flow'
MODES=('full','shuffled','true','mean','text')

def origin():
    guard()
    names=['complement_valid',*['complement_'+k for k in '0123'],*['complement_audit_'+k for k in '0123']]
    return dict(code=sha(Path(__file__)),runner=sha(ROOT/'bank_flow.py'),bank=bank_flow.provenance(),
                reports={k:sha(EXP/(k+'.json')) for k in names})

def join(ce,bank):
    assert len(ce)==2 and len(bank)==5
    a,b=ce
    assert a.shape==b.shape and a.shape[2]==11
    assert np.array_equal(np.sort(a[:,:,0],1),np.sort(b[:,:,0],1)) and not np.array_equal(a,b)
    out=[a,b,np.concatenate([b,bank[0]],axis=2),np.concatenate([b,bank[2]],axis=2)]
    assert all(np.isfinite(v).all() for v in out)
    return out

def validation(x):
    guard()
    ids=stage()['cand']
    score,sha256=channel.ce('valid',ids,x[:,:,212])
    k=stage()['lam']
    _,_,c,z,info=restore('valid')
    inv=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(k,axis=1),axis=1),axis=1)
    assert np.array_equal(c,k) and np.array_equal(np.take_along_axis(ids,inv,1),k)
    assert np.array_equal(np.take_along_axis(score[1,:,:,0],inv,1),z)
    assert info['sha']==sha256
    bank,rec=channel.validation(x)
    data=join(score,bank)
    return data,dict(bank=rec,ce=sha256,extra=[digest(a) for a in data])

def fold(tag):
    guard()
    fit,h,ids=parts(tag)
    t=meta('train')
    assert len(fit)==12000 and len(h)==4000
    assert not np.intersect1d(t['target'][fit],t['target'][h]).size
    assert len(np.unique(t['idx'][h]))==4000
    u=saved(tag)[0]
    v=read('window_fold',tag,fit,h,ids)
    bank,rec=channel.panel(tag,t['idx'][h],ids,u,v)
    score,sig=channel.ce(tag,ids,u)
    ref=get(EXP/f'complement_audit_{tag}.json')
    assert rec['panel']==ref['candidates'] and rec['data']==ref['features']
    assert ref['inputs']['complement']==sha(EXP/f'complement_{tag}.json')
    assert digest(score[1,:,:,0])==get(EXP/f'complement_{tag}.json')['tested']['values']
    e=join(score,bank)
    y=ids==t['target'][h,None]
    mask=y.any(1)
    return [a[mask] for a in e],y[mask].argmax(1),u[mask],v[mask],dict(
        bank=rec,ce=sig,extra=[digest(a) for a in e],n=int(mask.sum()))

def prepare(train,y,valid,x2,emit):
    guard()
    data=[np.empty((len(y),200,d),'f4') for d in (11,11,21,21)]
    proof=[]
    start=0
    for tag in '0123':
        guard()
        add,targets,u,v,rec=fold(tag)
        end=start+len(targets)
        assert np.array_equal(targets,y[start:end])
        assert np.array_equal(train[0][start:end,:,212],u) and np.array_equal(train[0][start:end,:,324],v)
        for a,b in zip(data,add):a[start:end]=b
        proof.append(rec)
        del add
        start=end
        emit('extra',tag,start)
    assert start==len(y)==15230
    once,rec=validation(valid[0])
    again,other=validation(x2)
    assert rec['ce']==other['ce'] and rec['extra']!=other['extra']
    assert not np.array_equal(once[1],again[1]) and np.array_equal(once[1][:,:,0],again[1][:,:,0])
    return data,once,again,proof+[rec,other]

def test():
    guard()
    channel.test()
    _,_,ids,z,rec=restore('valid')
    raw=saved('valid')[0]
    assert np.array_equal(ids,stage()['lam'])
    cand=stage()['cand']
    take=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),axis=1)
    v=np.take_along_axis(raw,take,1)
    x,h=channel.ce('valid',cand,v)
    assert np.array_equal(x[1],block(np.take_along_axis(z,take,1),v)) and h==rec['sha']
    a,b,u,v,proof=fold('0')
    assert all(len(t)==len(b)==proof['n'] for t in a)
    print(KEY,'PASS train and validation score alignment, widths',[t.shape[-1] for t in a],flush=True)

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:
        restrict()
        test()
    else:
        assert sys.argv[1:]==[KEY]
        bank_flow.run(KEY,MODES,origin,prepare)
