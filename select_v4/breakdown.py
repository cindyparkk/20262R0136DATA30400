"""Explain where input selection and ranking changes affect held-out queries."""
from rankers import *
def main():
    v=ROOT.parent/'contrast_v3/cache'
    y=split('test')['target']
    masks={}
    diag={}
    for n in (192,384):
        changed=(np.load(v/f'test_select_{n}.npz')['x']!=np.load(v/f'test_clean_{n}.npz')['x']).any(1)
        masks[n]=changed
        c=np.load(NEW/f'clean_{n}/test_select_rank.npy')
        s=np.load(NEW/f'select_{n}/test_select_rank.npy')
        plain=np.load(NEW/f'clean_{n}/test_clean_rank.npy')
        assert np.array_equal(c[~changed],plain[~changed])
        for name,z in [('different',changed),('identical',~changed)]:
            rec=dict(n=int(z.sum()),clean=hits(plain[z],y[z])['10'],infer=hits(c[z],y[z])['10'],
                train=hits(s[z],y[z])['10'],effect=paired(s[z],c[z],y[z]))
            diag[f'{n}_{name}']=rec
    for part in ('valid','test'):
        g=split(part)['target']
        stage=np.load(STORE/f'{part}_stage.npz')
        cand,lam=stage['cand'],stage['lam']
        final=np.load(STORE/f'new_{part}_fusion.npy')
        prev=np.load(STORE/f'old_{part}_fusion.npy')
        assert np.array_equal(prev[:,50:],final[:,50:])
        assert np.array_equal(np.sort(prev[:,:50],axis=1),np.sort(final[:,:50],axis=1))
        at200=hits(cand,g)['200'];at50=hits(lam,g)['50'];at10=hits(final,g)['10']
        ce=[]
        for mode in ['old','new']:
            score=np.load(STORE/f'{mode}_{part}_ce.npy')
            o=np.argsort(-score,axis=1,kind='stable')
            ce.append(np.take_along_axis(lam[:,:50],o,axis=1))
        diag[part]=dict(missed_at_retrieval=len(g)-at200,dropped_at_lambda=at200-at50,
                        missed_in_top50=at50-at10,found=at10,
                        ce_only_change=paired(ce[1],ce[0],g),fusion_change=paired(final,prev,g))
    write(OUT/'breakdown.json',diag)
    print(diag,flush=True)
if __name__=='__main__':main()
