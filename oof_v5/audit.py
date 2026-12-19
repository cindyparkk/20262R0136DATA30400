"""Reconstruct mining, checkpoints and held-out performance without displaying any text."""
from common5 import *
from measure import score,collect
import sys,csv
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as file:
        for buf in iter(lambda:file.read(1<<23),b''):h.update(buf)
    return h.hexdigest()
def audit_mining():
    import lightgbm as lgb
    t=split('train')['target'];folds=np.load(C/'folds.npy')
    assert len(set(t.tolist()))==16000
    meta=read(OUT/'lambda_folds.json')
    pred=np.load(CACHE/'oof.npy')
    rank=np.load(CACHE/'lam.npy')
    lex=np.load(CACHE/'fixed_pool.npy')
    check(lex)
    for x in ['valid','test']:
        assert np.intersect1d(t,split(x)['target']).size==0
    for j,note in enumerate(meta['folds']):
        held=(folds==j)
        fitting=np.flatnonzero(~held & (lex==t[:,None]).any(1))
        assert note['fold']==j and digest(fitting)==note['train_row_sha']
        assert not np.intersect1d(t[held],t[fitting]).size
        assert np.array_equal(np.load(C/f'fold{j}_cand.npy'),pred[held])
        model=lgb.Booster(model_file=str(CACHE/f'fold{j}_lambda.txt'))
        assert model.num_trees()==112 and model.feature_name()==meta['features']
        X=np.load(C/f'fold{j}_features.npy',mmap_mode='r')[:,:,36:122]
        s=model.predict(X.reshape(-1,86),num_threads=8).reshape(4000,200)
        assert np.array_equal(rank[held],np.take_along_axis(pred[held],np.argsort(-s,axis=1,kind='stable'),axis=1))
    sets={}
    for tag,pool in [('seen',np.load(CACHE/'seen.npy')),('oof',pred),('lam',rank),('spread',rank),('mixed',rank)]:
        g=np.load(CACHE/f'{tag}_groups.npy')
        assert digest(g)==read(OUT/f'{tag}_mining.json')['sha']
        check(g,4)
        assert np.array_equal(t,g[:,0])
        # Rank among incorrect products (1 = highest-scoring error).
        eq=pool[:,:50,None]==g[:,None,1:]
        assert np.all(eq.sum(1)==1)
        r=eq.argmax(1)
        gold=pool[:,:50]==t[:,None]
        wrong=r+1-(gold.any(1)[:,None] & (gold.argmax(1)[:,None]<r))
        lo,hi=([1,6,19],[5,18,49]) if tag in ('mixed','spread') else ([1,2,11],[1,10,30])
        assert ((wrong>=lo)&(wrong<=hi)).all()
        sets[tag]=dict(n=int(r.size),rank_min=wrong.min(0).tolist(),rank_max=wrong.max(0).tolist(),rank_mean=wrong.mean(0).tolist())
    assert np.array_equal(np.load(CACHE/'mixed_groups.npy'),np.load(CACHE/'spread_groups.npy'))
    write(OUT/'mining_audit.json',dict(folds=4,reranked_training_rows=16000,sets=sets))
    print('PASS mining, 4 held-out folds, 16000 rows, 4 distinct negative sets')
def audit_results():
    cfg=read(OUT/'choice.json');tags=cfg['models']
    valid=read(OUT/'valid.json')
    assert cfg['winner']==max(tags,key=lambda t:(valid[t]['fusion']['hits']['10'],valid[t]['ce']['hits']['10']))
    initial=filehash(RUN/'ce/epoch2.pt')
    for tag in tags[2:]:
        f=read(OUT/f'{tag}_fit.json')
        assert f['initial']==initial and f['steps']==500 and f['epochs']==1 and f['skipped']<15
        assert f['sha']==filehash(JOBS/tag/'best.pt')
    rows=[];pairs=[];details={}
    for part in ['valid','test']:
        report=read(OUT/(part+'.json'))
        assert report==collect(part,tags)
        st=loadstage(part);g=split(part)['target']
        c=st['cand'];l=st['lam']
        check(c);check(l);assert np.array_equal(np.sort(c,1),np.sort(l,1))
        ck=(c==g[:,None]).any(1);lk=(l[:,:50]==g[:,None]).any(1)
        for tag in tags:
            a=score(part,tag)
            ce=np.load((V4/'cache' if tag in ('old','new') else CACHE)/f'{tag}_{part}_ce.npy')
            assert ce.shape==(len(g),50) and np.isfinite(ce).all()
            for q,ls,z,p in zip(c,l,ce,a['fusion']):
                r0={x:i+1 for i,x in enumerate(q)}
                r1={x:i+1 for i,x in enumerate(ls[:50])}
                r2={ls[j]:i+1 for i,j in enumerate(sorted(range(50),key=lambda k:-z[k]))}
                pred=sorted(ls[:50],key=lambda x:-(2/(60+r0[x])+4/(60+r1[x])+4/(60+r2[x])))
                assert pred==p.tolist()
            hit=(a['fusion'][:,:10]==g[:,None]).any(1)
            details[part+'_'+tag]=[int((~ck).sum()),int((ck&~lk).sum()),int((lk&~hit).sum()),int(hit.sum())]
            for k in ('ce','fusion'):
                r=report[tag][k];h=r['hits']
                assert h['10']==sum(y in row[:10] for y,row in zip(g,a[k]))
                rows.append([part,tag,k,h['1']/20,h['10']/20,h['10'],h['50']/20])
                for ref,v in r['vs'].items():
                    assert v['won']-v['lost']==h['10']-report[ref][k]['hits']['10']
                    pairs.append([part,k,tag,ref,v['won'],v['lost'],v['pp'],*v['ci95']])
    for name,header,body in [('results','split model order recall1_pct recall10_pct hits10 recall50_pct',rows),
                       ('paired','split order model reference gained lost delta_pp low95 high95',pairs)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as file:
            w=csv.writer(file);w.writerow(header.split());w.writerows(body)
    write(OUT/'audit.json',dict(checked_checkpoints=len(tags)-2,ranking_rows=len(tags)*4000,
        error_order=['retriever_miss','lambda_miss','fusion_miss','hit'],errors=details))
    print('PASS',cfg['winner'],len(tags)*4000,'final rows')
if __name__=='__main__':
    if sys.argv[1]=='mine':audit_mining()
    else:audit_results()
