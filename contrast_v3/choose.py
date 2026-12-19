"""Lock short- and long-input configurations using validation only."""
from views import *
OUT=ROOT/'exports'
def main():
    scores={}
    for model in ['continue','aug','hard','combined','all_raw','all_clean','all_compact','all_long']:
        result=read(ROOT/'runs'/model/'result.json')
        cfg=result['config']
        kind=cfg['mode'] if cfg.get('loss')=='full_catalog' else 'raw_192'
        h=result['history']
        assert result['best_epoch']==max(h,key=lambda r:r['valid_hits']['10'])['epoch']
        scores[model]={kind:h[result['best_epoch']-1]['valid_hits']}
        write(OUT/f'train_{model}.json',result)
    for path in sorted(OUT.glob('valid_*.json')):
        doc=read(path)
        for key,v in doc['scores'].items():
            a=scores.setdefault(doc['model'],{})
            if key in a:assert a[key]['10']==v['10']
            a[key]=v
    write(OUT/'validation.json',scores)
    pairs=[dict(model=m,input=k,hits=s) for m,d in scores.items() for k,s in d.items()]
    for tag,limit in [('short',192),('long',384)]:
        cand=[x for x in pairs if int(x['input'].split('_')[-1])<=limit]
        selected=max(cand,key=lambda x:(x['hits']['10'],x['hits']['200'],x['hits']['1']))
        print(tag,selected)
        write(OUT/f'choice_{tag}.json',selected)
if __name__=='__main__':main()
