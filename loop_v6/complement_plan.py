"""Independent nested folds for a second, additional cross-encoder feature."""
from safe import *
from nested_quartets import verified,digest,TAGS
from view_dual import parts
from evaluate import paired
from matched_stack import top
from wide_groups import training_only
from aligned_audit import restrict
from cold_panels import fresh
import subprocess
KEY='complement_plan'
def plan(tag):
    guard()
    assert tag in TAGS
    fit,held,ids=parts(tag)
    t=meta('train')
    groups,order,proof=verified(tag)
    n=len(fit)
    assert n in (12000,16000) and n%32==0 and len(held)==len(ids)
    assert proof['fit']==digest(fit) and proof['held']==digest(held) and proof['candidates']==digest(ids)
    pos=t['target'][fit]
    labels=t['category'][fit]
    assert np.array_equal(groups[:,0],pos) and groups.shape==(n,4)
    assert not np.intersect1d(fit,held).size and np.array_equal(np.sort(order.ravel()),np.arange(n))
    distinct,counts=np.unique(groups[:,1:],return_counts=True)
    assert np.array_equal(distinct,np.sort(pos)) and (counts==3).all()
    index=np.empty(50000,'i4')
    index[pos]=np.arange(n)
    assert (labels[index[groups]]==labels[:,None]).all()
    if tag=='valid':
        assert np.array_equal(ids,stage()['lam']) and np.array_equal(fit,np.arange(16000))
        assert proof['group']==get(EXP/'wide_groups.json')['arms']['four']['group']
    else:
        assert not np.intersect1d(t['target'][held],groups).size
        assert proof['sampling']==get(EXP/'cascade_plan.json')['splits'][tag]['negatives']
    return fit,held,ids,groups,order,proof

def encode(z):
    assert z.dtype==np.float32 and z.shape[1]==200 and np.isfinite(z).all()
    assert np.array_equal(z.astype('f2').astype('f4'),z)
    low=z.min(1,keepdims=True)
    high=z.max(1,keepdims=True)
    scale=(high-low)/255.
    # Encode endpoints exactly. Constant rows have no influence on within-query order.
    code=np.rint((z-low)/np.where(scale>0,scale,1.)).clip(0,255).astype(np.uint8)
    bounds=np.column_stack((low,high)).astype('<f2').view('u1')
    buf=np.column_stack((bounds,code)).tobytes()
    return subprocess.run(['zstd','-6','-q','-c'],input=buf,check=True,stdout=subprocess.PIPE).stdout
def decode(blob,n):
    buf=subprocess.run(['zstd','-qd','-c'],input=blob,check=True,stdout=subprocess.PIPE).stdout
    a=np.frombuffer(buf,np.uint8).reshape(n,204)
    bounds=a[:,:4].copy().view('<f2').astype('f4')
    scale=(bounds[:,1:]-bounds[:,:1])/255.
    assert np.isfinite(bounds).all() and (scale>=0).all()
    z=bounds[:,:1]+scale*a[:,4:]
    assert z.shape==(n,200) and np.isfinite(z).all() and z.dtype==np.float32
    return z

def stats(raw,ids,y,prior):
    z=decode(encode(raw),len(ids))
    diff=np.abs(raw-z)
    assert np.all(diff.max(1)<=np.ptp(raw,axis=1)/510.+1.e-5)
    truth=top(raw,ids)
    quant=top(z,ids)
    ref=top(prior,ids)
    return dict(n=len(z),pairs=z.size,raw=digest(raw),values=digest(z),hits=r10(truth,y),
                compressed=r10(quant,y),baseline=r10(ref,y),error=float(diff.max()),
                delta=paired(truth,ref,y),rounding=paired(quant,truth,y))

def save_scores(tag,z,info):
    guard()
    name='complement_'+tag
    p=D/(name+'.bin.zst')
    dest=EXP/(name+'.json')
    assert not dest.exists() and not p.exists() and info['tag']==tag
    packed=encode(z)
    rec=info['tested']
    assert digest(z)==rec['raw'] and digest(decode(packed,len(z)))==rec['values']
    fresh(p,packed)
    assert digest(decode(p.read_bytes(),len(z)))==rec['values']
    save(dest,dict(**info,sha=sha(p),bytes=p.stat().st_size))
def test():
    guard()
    training_only()
    restrict()
    rng=np.random.default_rng(1016)
    z=rng.standard_normal((113,200)).astype('f2').astype('f4')
    z[1]=.625
    q=decode(encode(z),len(z))
    assert np.all(np.abs(q-z).max(1)<=np.ptp(z,axis=1)/510.+1.e-5) and np.array_equal(q[1],z[1])
    position=rng.permutation(200)
    assert np.array_equal(q[:,position],decode(encode(z[:,position]),len(z)))
    held=[]
    for tag in TAGS:
        fit,rows,ids,g,order,proof=plan(tag)
        if tag!='valid':held.append(rows)
        print(KEY,tag,len(fit),len(rows),g.size,order.shape,flush=True)
    assert np.array_equal(np.sort(np.concatenate(held)),np.arange(16000))
    print(KEY,'PASS',flush=True)
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
