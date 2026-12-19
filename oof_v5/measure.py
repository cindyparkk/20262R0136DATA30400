"""Use a single candidate set, LambdaRank and fusion rule across all models."""
from common5 import *
import sys
def score(part,tag):
    stage=loadstage(part)
    candidates=stage['lam']
    scores=np.load((V4/'cache' if tag in ('old','new') else CACHE)/f'{tag}_{part}_ce.npy')
    assert scores.shape==(2000,50) and np.isfinite(scores).all()
    order=np.argsort(-scores,axis=1,kind='stable')
    r=fused_order(stage['pos'],order,[2,4,4])
    ce,final=[np.take_along_axis(candidates[:,:50],i,axis=1) for i in [order,r]]
    check(ce,50);check(final,50)
    if tag in ('old','new'):
        assert np.array_equal(np.load(V4/'cache'/f'{tag}_{part}_fusion.npy')[:,:50],final)
    return dict(ce=ce,fusion=final)
def collect(part,tags):
    y=split(part)['target']
    scores={t:score(part,t) for t in tags}
    out={}
    for t,r in scores.items():
        out[t]={}
        for key,item in r.items():
            out[t][key]=dict(hits=hits(item,y),vs={u:paired(item,s[key],y) for u,s in scores.items() if u!=t})
        print(part,t,'CE & fusion',*[out[t][k]['hits']['10'] for k in ['ce','fusion']],flush=True)
    return out
if __name__=='__main__':
    mode=sys.argv[1];tags=['old','new','seen','oof','lam','spread','mixed','review']
    if mode=='lock':
        v=collect('valid',tags)
        key=lambda t:(v[t]['fusion']['hits']['10'],v[t]['ce']['hits']['10'])
        winner=max(tags,key=key)
        write(OUT/'valid.json',v)
        write(OUT/'choice.json',dict(winner=winner,models=tags,rule='maximum validation fusion recall@10; ties use validation CE recall@10, then earliest configuration',weights=[2,4,4]))
        print('VALIDATION LOCK',winner)
    elif mode=='test':
        cfg=read(OUT/'choice.json')
        assert tags==cfg['models']
        assert collect('valid',tags)==read(OUT/'valid.json')
        write(OUT/'test.json',collect('test',tags))
