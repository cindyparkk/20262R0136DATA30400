"""Offline, label-free review cleanup. Only numeric diagnostics are exported."""
import html,re,sys
from tokenizers import Tokenizer
from views import *
from dataio import BASE
BREAK=re.compile(r'(?i)<\s*br\s*/?\s*>')
MARKUP=re.compile(r'(?is)\[\[\s*(?:ASIN|VIDEOID|VIDEO|IMAGE)\s*:\s*[\w-]+\s*([^\]]*)\]\]')
URL=re.compile(r'(?i)(?:https?://|www\.)[^\s<>]+')
INVISIBLE=re.compile(r'[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufe0e\ufe0f\U0001f000-\U0001faff\u2600-\u27bf]+')
REPEAT=re.compile(r'([.,!?~_*=\x60])\1+')
MAPPING=str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','–':'-','—':'-','…':'.','−':'-','″':'"','′':"'",'•':' '})
PUNCT=re.compile(r"""(?<!\d)\.|\.(?!\d)|(?<!\w)[/+-]|[/+-](?!\w)|(?<!\d)["']|(?<!\d)[:,]|[:,](?!\d)|[!?()\[\]{}|;~\x60_*<>\\]+""")
FILLER=re.compile(r'(?i)\b(?:i|me|my|mine|we|our|ours|you|your|yours|he|she|his|her|the|a|an|as|is|am|are|was|were|be|been|being|have|has|had|to|of|for|and|or|it|its|this|that|these|those|so|there|they|them|their|very|really|just|also|even|on|in|at|with|from|myself|which|would|will|by|but|then|do|did|does)\b')
def normalize(s):
    if '&' in s:s=html.unescape(s)
    s=MARKUP.sub(r' \1 ',BREAK.sub(' ',s))
    s=INVISIBLE.sub(' ',URL.sub(' ',s)).translate(MAPPING)
    return ' '.join(REPEAT.sub(r'\1',s).split())
def compact(s,focus=False):
    s=re.sub(r"(?i)\b(can|won|shan|[a-z]+n)'t\b",lambda m:({'can':'can','won':'will','shan':'shall'}.get(m[1].lower(),m[1][:-1])+' not'),s)
    s=re.sub(r"(?i)\b([a-z]+)'(?:ve|m|s|re|d|ll)\b",r'\1',s)
    s=PUNCT.sub(' ',s)
    if focus:s=FILLER.sub(' ',s)
    return ' '.join(s.split())
def transform(s,kind):
    if kind=='raw':return s
    x=normalize(s)
    if kind=='clean':return x
    return compact(x,kind=='focus') or x
def pack_lists(seq,width):
    out=np.zeros(width,np.int32);out[0]=101
    take=[0]*5;left=width-6
    for j,r in enumerate(sorted(range(5),key=lambda r:min(510,len(seq[r])))):
        take[r]=min(len(seq[r]),left//(5-j))
        left-=take[r]
    p=1
    for r,n in enumerate(take):
        out[p:p+n]=seq[r][:n]; out[p+n]=102;p+=n+1
    return out,p
def check():
    for m in ['clean','compact','focus']:
        for token in ['12.75','3/4','A24-6S','12×18','42"','20%','30°C','9:16','12.00V']:
            assert token in transform('Great! <br/> '+token+' ...',m)
        assert 'br' not in transform('clean<BR />clean &amp; clear',m)
        assert 'not' in transform('not good',m)
    assert 'not' in transform("doesn’t", 'focus')
def run(part):
    check()
    tokpath=BASE/'model/tokenizer.json'
    assert hashlib.sha256(tokpath.read_bytes()).hexdigest()==hashlib.sha256((BASE/'frozen_compare/mlm/model/tokenizer.json').read_bytes()).hexdigest()
    tok=Tokenizer.from_file(str(tokpath));tok.no_padding();tok.no_truncation()
    q=read(BASE/'data/train_gold.json')
    ix=split(part)['idx']
    rows=[item['text'] for j in ix for item in q[j]['reviews']]
    stats={'n':len(ix),'reviews':len(rows),'html_breaks':sum(len(BREAK.findall(s)) for s in rows),
           'has_html':sum(bool(BREAK.search(s)) for s in rows),'repeated':sum(bool(REPEAT.search(s)) for s in rows)}
    for kind in ['raw','clean','compact','focus']:
        packed={w:[] for w in (192,384)}
        lengths=[];unknown=0
        for j in range(0,len(rows),200):
            batch=tok.encode_batch([transform(t,kind) for t in rows[j:j+200]],add_special_tokens=False)
            seq=[a.ids for a in batch]
            lengths.extend(map(len,seq))
            unknown+=sum(a.count(100) for a in seq)
            for i in range(0,len(seq),5):
                for width in packed:
                    packed[width].append(pack_lists(seq[i:i+5],width))
        sizes=np.asarray(lengths).reshape(-1,5).sum(1)+6
        report={'total_body':int(sum(lengths)),'mean_untruncated':float(sizes.mean()),'median':float(np.median(sizes)),'unk':unknown}
        for width,t in packed.items():
            x=np.stack([a for a,b in t])
            l=np.asarray([b for a,b in t],np.int32)
            assert np.array_equal(np.minimum(sizes,width),l)
            if kind=='raw' and width==192:
                assert np.array_equal(x,np.load(F/'cache/mlm_ids.npy')[50000+ix])
            np.savez(CACHE/f'{part}_{kind}_{width}.npz',x=x,l=l)
            report[str(width)]={'truncated':int((sizes>width).sum()),'mean_input':float(l.mean())}
        stats[kind]=report
        print(part,kind,report,flush=True)
    write(ROOT/'exports'/f'clean_{part}.json',stats)
if __name__=='__main__':
    for p in sys.argv[1:]:run(p)
