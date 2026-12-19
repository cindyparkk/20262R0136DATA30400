"""Lock reranker choices on validation, then compare against internal test."""
from dataio import *
import sys
CE_KEYS=('direct','cascade')
METHODS=['retriever','lambda','direct','cascade','fusion']
def load(part):
    a,b=[np.load(C/(part+'_'+tag+'.npy')) for tag in ('cand','lambda')]
    for x in a,b:check(x)
    assert np.array_equal(np.sort(a,axis=1),np.sort(b,axis=1))
    # Rank of each of the 50 LambdaRank candidates in the full ensemble.
    r=(a[:,None,:]==b[:,:50,None]).argmax(2)
    assert np.array_equal(np.take_along_axis(a,r,axis=1),b[:,:50])
    return a,b,r+1

def ce(part,epoch,key):
    s=np.load(C/(part+str(epoch)+'_'+key+'.npy'))
    assert s.shape==(2000,50) and np.isfinite(s).all()
    return np.argsort(-s,axis=1,kind='stable')
def reord(base,ix):
    out=base.copy()
    out[:,:50]=np.take_along_axis(base[:,:50],ix,axis=1)
    return out

def fused_order(r,ce_order,weights):
    # Uniform reciprocal-rank smoothing c=60. Integer weights sum to 10.
    w0,w1,w2=weights
    ce_rank=np.argsort(ce_order,axis=1)+1
    s=w0/(60.+r)+w1/(60.+np.arange(1,51))[None,:]+w2/(60.+ce_rank)
    return np.argsort(-s,axis=1,kind='stable')

def choose():
    a,b,r=load('valid')
    gold=split('valid')['target']
    h={'retriever':hits(a,gold),'lambda':hits(b,gold)}
    assert h['retriever']==read(F/'exports/validation.json')['valid']['word_plus_all_four']
    assert h['lambda']==read(E/'lambda.json')['valid_hits']
    history={key:[] for key in CE_KEYS}
    chosen={}
    for key,base in zip(CE_KEYS,(a,b)):
        for epoch in range(1,4):
            rank=ce('valid',epoch,key)
            history[key].append(hits(reord(base,rank),gold))
        best=max(range(3),key=lambda i:history[key][i]['10'])
        chosen[key]=best+1
        h[key]=history[key][best]
    order=ce('valid',chosen['cascade'],'cascade')
    searches=[]
    # All three terms contribute in G. Pure variants are reported separately.
    for w0 in range(1,9):
        for w1 in range(1,10-w0):
            weights=[w0,w1,10-w0-w1]
            o=fused_order(r,order,weights)
            hit=int((np.take_along_axis(b[:,:50],o[:,:10],axis=1)==gold[:,None]).any(1).sum())
            searches.append(dict(weights=weights,hits10=hit))
    best=max(searches,key=lambda p:p['hits10'])
    h['fusion']=hits(reord(b,fused_order(r,order,best['weights'])),gold)
    assert h['fusion']['10']==best['hits10']
    best_method=max(METHODS,key=lambda key:h[key]['10'])
    output=dict(valid=h,valid_history=history,epochs=chosen,weights=best['weights'],
                fusion_grid=searches,selected_by_valid=best_method,test_epochs=sorted(set(chosen.values())))
    write(E/'selected.json',output)
    print('LOCKED',chosen,best,best_method,output['test_epochs'],h,flush=True)

def predict(part,choice):
    a,b,r=load(part)
    direct=ce(part,choice['epochs']['direct'],'direct')
    cascade=ce(part,choice['epochs']['cascade'],'cascade')
    pred=dict(retriever=a,**{'lambda':b},direct=reord(a,direct),cascade=reord(b,cascade),
              fusion=reord(b,fused_order(r,cascade,choice['weights'])))
    for name,x in pred.items():
        check(x)
        assert np.array_equal(np.sort(x,axis=1),np.sort(a,axis=1))
        if name in ('direct','cascade','fusion'):
            ref=a if name=='direct' else b
            assert np.array_equal(np.sort(x[:,:50],axis=1),np.sort(ref[:,:50],axis=1))
    return pred

def paired(a,b,y):
    x=(a[:,:10]==y[:,None]).any(1);z=(b[:,:10]==y[:,None]).any(1)
    diff=x.astype(int)-z.astype(int)
    counts=np.bincount(diff+1,minlength=3)
    draws=np.random.default_rng(304).multinomial(len(y),counts/len(y),size=10000)
    interval=np.quantile((draws[:,2]-draws[:,0])*100/len(y),[.025,.975])
    return dict(won=int(counts[2]),lost=int(counts[0]),both=int((x&z).sum()),neither=int((~x&~z).sum()),
                pp=round(100*float(diff.mean()),6),ci95=[round(float(x),3) for x in interval])

def evaluate():
    choice=read(E/'selected.json')
    for part in ['valid','test']:
        pred=predict(part,choice)
        y=split(part)['target']
        h={name:hits(x,y) for name,x in pred.items()}
        for name,p in pred.items():
            for cut,cnt in h[name].items():
                assert cnt==sum(int(g in row[:int(cut)]) for g,row in zip(y,p))
        if part=='valid':
            assert h==choice['valid']
            continue
        assert h['retriever']==read(F/'exports/test.json')['hits']['word_plus_all_four']
        stats={a+'_vs_'+b:paired(pred[a],pred[b],y) for a in METHODS for b in METHODS if a!=b}
        for k in METHODS:
            np.save(C/('test_pred_'+k+'.npy'),pred[k])
        write(E/'test.json',dict(n=len(y),hits=h,selected_by_valid=choice['selected_by_valid'],paired=stats))
        print('TEST',h)
        print('SELECTED',choice['selected_by_valid'])
if __name__=='__main__':
    if sys.argv[1]=='select': choose()
    elif sys.argv[1]=='test':evaluate()
