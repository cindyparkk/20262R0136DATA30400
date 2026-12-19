"""Emit exactly one row per official query, preserving original order."""
from rank_joint import *
import csv,gc,io,os

def write_final(test,pred):
    ids=[q['query_id'] for q in test]
    items=[p['item_id'] for p in catalog()]
    assert len(ids)==len(set(ids))==N==19858 and len(items)==len(set(items))==50000
    assert [q['query_id'] for q in queries()]==ids
    assert pred.shape==(N,10)
    check(pred)
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    header=['query_id']+['item_id_%d'%j for j in range(1,11)]
    w.writerow(header)
    for key,row in zip(ids,pred):w.writerow([key]+[items[i] for i in row])
    blob=buf.getvalue().encode('utf-8')
    buf.seek(0)
    reader=csv.reader(buf,strict=True)
    assert next(reader)==header
    parts=list(reader)
    assert len(parts)==N
    for key,row,line in zip(ids,pred,parts):
        assert line==[key]+[items[j] for j in row] and len(set(line[1:]))==10
    dst=HOME/'2025320572_final.csv'
    tmp=dst.with_suffix('.part')
    assert not dst.exists() and not tmp.exists()
    with tmp.open('xb') as out:
        out.write(blob);out.flush();os.fsync(out.fileno())
    assert tmp.read_bytes()==blob and not dst.exists()
    tmp.rename(dst)
    progress('CSV_READY',N,len(blob),sha(dst))

def finish(test,ranks,vectors,cand,rr,scores,view,tax):
    guard()
    assert cand.shape==(N,200) and scores.shape==(N,200,3) and np.isfinite(scores).all()
    progress('export_start',len(cand))
    net=Joint(test)
    keys=['word','bm25','char4','mlm','dlm','ltg','nomic']
    assert set(keys)|{'multi'}==set(ranks)
    context=checked_feedback.context_valid('register',progress)
    attrs,obs=feedback(net.train,test,20000+np.arange(N),cand,context)
    del context
    gc.collect()
    lex,shape=net.extra_data(20000+np.arange(N),cand)
    taken=np.zeros(N,'i4')
    final=np.full((N,10),-1,'i4')
    for ix,n in groups():
        guard()
        rows=20000+ix
        raw,graph=net.panels(rows,cand[ix],view[ix])
        rk={k:ranks[k][ix] for k in keys}
        vec={k:v[ix] for k,v in vectors.items() if k!='multi'}
        columns=net.columns(rows,rk,vec,cand[ix],rr[ix],scores[ix,:,:2],view[ix],tax[ix])
        out,_=net.finish_score(*columns,scores[ix],raw,graph,attrs[ix],obs[ix],cand[ix],lex[ix],shape[ix])
        final[ix[:n]]=out[:n]
        taken[ix[:n]]+=1
        progress('ranked',int(taken.sum()),N)
        del columns,raw,graph
        gc.collect()
    assert (taken==1).all()
    write_final(test,final)
