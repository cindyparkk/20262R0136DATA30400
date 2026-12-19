"""Mine candidates with a lexical teacher that excludes two entire training folds.
Only selected column offsets in the fixed, label-independent pool are retained.
"""
from safe import *
import lightgbm as lgb
from itertools import combinations
PAIRS=[''.join(map(str,x)) for x in combinations(range(4),2)]
FIRST='e379a24cbce835de2261e4ddfb27bbdfea2c1b21de3e4a062abeeecdb442c931'
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def data():
    guard()
    f=np.load(V1/'cache/folds.npy')
    pool=np.load(V5/'cache/fixed_pool.npy')
    tm=meta('train')
    assert np.bincount(f).tolist()==[4000]*4 and len(np.unique(tm['target']))==16000
    check(pool)
    assert pool.shape==(16000,200)
    return f,pool,tm

def fit(code,features,f,pool,tm,setup):
    guard()
    dest=D/f'nested_{code}.npy';stamp=EXP/f'nested_{code}.json'
    assert not dest.exists() and not stamp.exists()
    excluded=np.isin(f,[int(c) for c in code])
    label=pool==tm['target'][:,None]
    hold=np.flatnonzero(excluded)
    rows=np.flatnonzero(~excluded&label.any(1))
    assert len(hold)==4000*len(code) and len(rows)>0
    assert np.all(label[rows].sum(1)==1)
    assert len(rows)+int((~label.any(1)&~excluded).sum())+len(hold)==len(f)
    assert not np.intersect1d(tm['target'][rows],tm['target'][hold]).size
    if len(code)==1:
        src=V5/'cache'/f'fold{code}_lambda.txt'
        log=setup['folds'][int(code)]
        assert log['fold']==int(code) and digest(rows)==log['train_row_sha']
        model=lgb.Booster(model_file=str(src))
        origin=sha(src)
    else:
        assert code in PAIRS
        params=dict(setup['parameters'])
        params['num_threads']=6
        ds=lgb.Dataset(features[rows].reshape(-1,86),label=label[rows].astype('float32').ravel(),
                       group=[200]*len(rows),feature_name=setup['features'])
        def tick(env):
            if env.iteration%14==0:guard()
        model=lgb.train(params,ds,112,callbacks=[tick])
        origin=hashlib.sha256(model.model_to_string().encode()).hexdigest()
    assert model.feature_name()==setup['features'] and model.num_feature()==86
    best=np.empty((len(hold),48),np.uint8)
    for j in range(0,len(hold),500):
        guard()
        ix=hold[j:j+500]
        score=model.predict(features[ix].reshape(-1,86),num_threads=6).reshape(len(ix),200)
        assert np.isfinite(score).all()
        best[j:j+len(ix)]=np.argsort(-score,axis=1,kind='stable')[:,:48]
    assert np.all(np.diff(np.sort(best.astype('int32'),axis=1),axis=1)>0)
    persist(dest,best)
    save(stamp,dict(code=code,n_fit=len(rows),n_held=len(hold),fit=digest(rows),held=digest(hold),
         features=86,teacher=origin,pool=digest(pool),sha=sha(dest),script=sha(Path(__file__))))
    print('nested',code,len(rows),len(hold),'OK',flush=True)

def train(worker):
    assert worker in (0,1)
    f,pool,tm=data()
    features=np.load(V5/'cache/fixed_features.npy',mmap_mode='r')
    setup=get(V5/'exports/lambda_folds.json')
    assert features.shape==(16000,200,86) and len(setup['features'])==86
    assert setup['features'][0]=='word_doc' and setup['trees']==112
    for code in (['0','1','2','3']+PAIRS)[worker::2]:
        stamp=EXP/f'nested_{code}.json'
        if stamp.exists() and len(code)==1:
            # Existing single exclusions used exactly the same four frozen teachers.
            info=get(stamp)
            assert info['script'] in (FIRST,sha(Path(__file__)))
            assert info['teacher']==sha(V5/'cache'/f'fold{code}_lambda.txt')
            assert info['sha']==sha(D/f'nested_{code}.npy') and info['pool']==digest(pool)
            assert info['fit']==setup['folds'][int(code)]['train_row_sha']
            continue
        fit(code,features,f,pool,tm,setup)

def hard(tag):
    guard()
    f,pool,tm=data()
    assert tag in ('0','1','2','3','valid')
    active=np.ones(len(f),bool) if tag=='valid' else f!=int(tag)
    got=np.zeros(len(f),bool)
    items=np.empty((3,len(f),4),np.int32)
    for g in range(4):
        if str(g)==tag:continue
        code=str(g) if tag=='valid' else ''.join(sorted([str(g),tag]))
        p=D/f'nested_{code}.npy'
        stamp=get(EXP/f'nested_{code}.json')
        assert stamp['script']==sha(Path(__file__)) or (len(code)==1 and stamp['script']==FIRST)
        assert stamp['sha']==sha(p) and stamp['pool']==digest(pool)
        assert stamp['code']==code
        excluded=np.isin(f,[int(c) for c in code])
        hold=np.flatnonzero(excluded)
        assert digest(hold)==stamp['held'] and np.all(excluded[~active])
        loc=f[hold]==g
        qi=hold[loc]
        assert len(qi)==4000 and np.all(active[qi]) and not np.any(got[qi])
        got[qi]=True
        top=np.take_along_axis(pool[qi],np.load(p)[loc],axis=1)
        check(top)
        rng=np.random.default_rng(6001+g)
        for i,candidates in zip(qi,top):
            y=tm['target'][i]
            wrong=candidates[candidates!=y]
            items[:,i,0]=y
            for j,(lo,hi) in enumerate([(0,6),(6,17),(17,46)],1):
                items[:,i,j]=rng.choice(wrong[lo:hi],3,replace=False)
    assert np.array_equal(got,active)
    out=items[:,active].copy()
    assert np.all(out[:,:,0]==tm['target'][active])
    check(np.column_stack([out[0,:,0],out[:,:,1:].transpose(1,0,2).reshape(len(out[0]),9)]))
    return out
if __name__=='__main__':
    if sys.argv[1:] in (['0'],['1']):train(int(sys.argv[1]))
    elif sys.argv[1:]==['audit']:
        for tag in ('0','1','2','3','valid'):
            g=hard(tag)
            print('nested audit',tag,g.shape)
    else:raise ValueError('0, 1, or audit')
