"""Whole WordPiece span selection from cleaned reviews and catalog frequency only."""
from safe import *
from mlm_fields import inputs
from tokenizers import Tokenizer
from hybrid import priors
from nested import digest
MAX=18

def resources():
    docs,rows=inputs()
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    assert tok.token_to_id('[MASK]')==103 and tok.get_vocab_size()==30522
    cont=np.zeros(30528,bool)
    for k in range(104,30522):cont[k]=tok.id_to_token(k).startswith('##')
    scale=priors(docs).numpy()
    return docs,rows[:16000],cont,scale

def words(row,cont):
    # A separator always ends the preceding word and the review.
    pos=1
    review=0
    groups={}
    while pos<len(row) and row[pos]!=0:
        if row[pos]==102:
            review+=1
            pos+=1
            continue
        end=pos+1
        while end<len(row) and cont[row[end]]:end+=1
        word=tuple(row[pos:end])
        if not cont[row[pos]]:groups.setdefault(word,[]).append((review,pos))
        pos=end
    assert review==5
    return groups

def select(row,cont,scale):
    groups=words(row,cont)
    budget=max(1,int(.20*np.sum(row>103)))
    entries=[]
    for word,spans in groups.items():
        if len(word)>4:continue
        freq=scale[list(word)]
        if np.min(freq)<=0:continue
        reviews={s for s,p in spans}
        # Favor broad support and rare catalog terms, but penalize fragmented words.
        weight=float(freq.mean())*len(reviews)**.7/len(word)**.4
        entries.append((weight,word,spans))
    entries.sort(key=lambda x:-x[0])
    selected=[]
    used=0
    for value,word,spans in entries:
        count=len(word)*len(spans)
        if count>budget or used+len(word)>MAX:continue
        selected.append((value,word,spans))
        budget-=count
        used+=len(word)
        if used==MAX:break
    masked=row.copy()
    index=np.zeros(MAX,np.int32)
    mass=np.zeros(MAX,np.float32)
    k=0
    for value,word,spans in selected:
        for _,offset in spans:masked[offset:offset+len(word)]=103
        # Score each type once, averaging the log probabilities of its pieces.
        first=spans[0][1]
        index[k:k+len(word)]=np.arange(first,first+len(word))
        mass[k:k+len(word)]=value/len(word)
        k+=len(word)
    mass/=max(1.e-8,float(mass.sum()))
    return masked,index,mass

def build(row,cont,scale):
    guard()
    out=[np.stack(z) for z in zip(*(select(r,cont,scale) for r in row))]
    x,i,w=out
    assert np.array_equal(x==0,row==0) and np.array_equal(x==102,row==102)
    assert np.all((x==row)|(x==103)) and (i.shape==w.shape==(len(row),MAX))
    assert np.all((i>0)==(w>0)) and np.allclose(w.sum(1),(w.sum(1)>0).astype('float32'))
    assert (np.take_along_axis(x,i,1)[w>0]==103).all()
    assert ((x!=row).sum(1)<=np.maximum(1,(.2*(row>103).sum(1)).astype(int))).all()
    return x,i,w

def verify(row,blocks,cont):
    # Independently check complete words and all exact repetitions in the five reviews.
    x,i,w=blocks
    for r,s,j,m in zip(row,x,i,w):
        mask=s!=r
        start=np.flatnonzero((~cont[r])&(r!=0))
        groups={}
        for a,b in zip(start,np.r_[start[1:],len(start)+int(cont[r].sum())]):
            if r[a] in (101,102):continue
            assert mask[a:b].all() or not mask[a:b].any()
            signature=tuple(r[a:b])
            groups.setdefault(signature,[]).append((a,b,bool(mask[a])))
        indices=[]
        for spans in groups.values():
            assert len(set(z for _,_,z in spans))==1
            u,v,z=spans[0]
            if z:indices.extend(range(u,v))
        assert sorted(indices)==sorted(j[m>0].tolist())

def synthetic():
    c=np.zeros(256,bool);c[129]=True
    s=np.zeros(256,np.float32);s[[128,129]]=5
    row=np.array([101,128,129,102,128,129,102]+[117]*20+[102,102,102,0],np.int32)
    x,i,w=build(row[None,:],c,s)
    assert np.array_equal(np.flatnonzero(x[0]!=row),[1,2,4,5])
    assert list(i[0,:2])==[1,2] and np.isclose(w[0,:2],.5).all()
    verify(row[None,:],(x,i,w),c)
    blank=np.array([[101,102,102,102,102,102,0]],np.int32)
    x,i,w=build(blank,c,s)
    assert np.array_equal(blank,x) and not i.any() and not w.any()

def split():
    fold=np.load(V1/'cache/folds.npy')
    outer=np.flatnonzero(fold==0)
    assert len(outer)==4000
    # Choose a fixed cohort without looking at the answers or the original rank.
    take=np.random.default_rng(39917).choice(len(outer),1024,replace=False)
    select=outer[take]
    candidates=np.load(V1/'cache/fold0_cand.npy')
    check(candidates)
    return outer,take,select,candidates

def run():
    guard()
    synthetic()
    docs,rows,c,s=resources()
    outer,take,select,cand=split()
    q=rows[select]
    data=build(q,c,s)
    verify(q,data,c)
    mask,i,w=data
    diff=(q!=mask).sum(1)
    assert np.all((diff==0)==(w.sum(1)==0))
    result=dict(source=sha(Path(__file__)),inputs=sha(ROOT/'mlm_fields.py'),weight=sha(ROOT/'hybrid.py'),
        n=len(q),tokens=int(diff.sum()),positions=int((w>0).sum()),empty=int((diff==0).sum()),
        targets=digest(i),masses=digest(w),masked=digest(mask),docs=digest(docs),candidates=digest(cand),
        cohort=digest(select),held=digest(outer),samples=digest(take))
    dest=EXP/'prob_masks.json'
    if dest.exists():assert result==get(dest)
    else:save(dest,result)
    print('masked panel PASS',len(q),result['tokens'],result['positions'],result['empty'])
if __name__=='__main__':run()
