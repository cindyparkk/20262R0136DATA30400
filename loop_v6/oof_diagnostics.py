"""Train-only diagnostics of OOF drift and disagreement. No fitted weights or tuning."""
from safe import *
from trial_close import read_fold
from trial_relation import load
from trial_ce_oof import load_block

def standard(z):
    return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(1.e-6)

def summarize(c,y,a,b,u):
    check(c)
    assert all(np.isfinite(z).all() and z.shape==c.shape for z in (a,b,u))
    present=(c==y[:,None])
    inside=present.any(1)
    truecol=present.argmax(1)
    values={}
    masks={}
    x,k,v=map(standard,(a,b,u))
    for name,z in [('cls',a),('kernel',b),('near',u),('both',x+k),('replace',v+k),('all',x+k+v)]:
        order=np.argsort(-z,axis=1,kind='stable')
        h=np.take_along_axis(present,order,1)
        counts=[int(h[:,:j].sum()) for j in (1,10,50,200)]
        assert counts[-1]==int(inside.sum())
        top=np.take_along_axis(c,order[:,:10],1)
        assert r10(top,y)==counts[1]
        low=z[inside].copy()
        true=low[np.arange(len(low)),truecol[inside]].copy()
        low[np.arange(len(low)),truecol[inside]]=-np.inf
        margin=true-np.partition(low,-10,axis=1)[:,-10]
        assert np.count_nonzero(margin>0)<=counts[1]<=np.count_nonzero(margin>=0)
        logsum=np.logaddexp.reduce(z[inside].astype(np.float64),1)
        values[name]=dict(counts=counts,mean=float(z.mean()),sd=float(z.std(1).mean()),
                    nll=float((logsum-true).mean()),spread=np.quantile(margin,[.1,.5,.9]).tolist())
        masks[name]=h[:,:10].any(1)
    union=masks['cls']|masks['near']|masks['kernel']
    return dict(scores=values,union=int(union.sum()),
                only={m:int((masks[m]&~masks[n]&~masks[o]).sum()) for m,n,o in [
                    ('cls','near','kernel'),('near','kernel','cls'),('kernel','cls','near')]},
                missed_new=int((masks['both']&~masks['all']).sum()),
                gained_new=int((masks['all']&~masks['both']).sum()))

def run():
    guard()
    label=meta('train')['target']
    f=np.load(V1/'cache/folds.npy')
    assert np.bincount(f).tolist()==[4000]*4 and len(np.unique(label))==16000
    report=[]
    for i in range(4):
        guard()
        tag=str(i)
        path=EXP/f'near_fold{i}.json'
        if not path.is_file():break
        c=np.load(V1/'cache'/f'fold{i}_cand.npy')
        a=load_block(tag,c)
        b,_=load(tag,c)
        z=read_fold(i,c)
        g=summarize(c,label[f==i],a,b,z)
        rec=get(path)
        hits=[s['counts'][1] for s in g['scores'].values()]
        assert hits[:3]==[*rec['prior'],rec['hits']]
        assert hits[-1]-hits[-3]==g['gained_new']-g['missed_new']
        g['source']=sha(path)
        report.append(g)
        print('OOF',i+1,hits,'unique',g['only'],'delta',g['gained_new'],g['missed_new'],flush=True)
    if len(report)==4:
        summary={name:np.sum([g['scores'][name]['counts'] for g in report],axis=0).tolist() for name in report[0]['scores']}
        assert all(v[-1]==15230 for v in summary.values())
        dest=EXP/'oof_diagnostics.json'
        payload=dict(folds=report,summary=summary,n=16000,code=sha(Path(__file__)))
        if dest.exists():assert get(dest)==payload
        else:save(dest,payload)
        print('OOF totals',summary)
if __name__=='__main__':run()
