"""Build unlabeled tokenizer inputs. No model training, no network calls."""
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

SHA = {
    "data/catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "data/train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
}

KEY=Path.cwd().name
REGISTRY=json.loads((Path(__file__).resolve().parent/'manifest.json').read_text())
META=REGISTRY[KEY]
for fn,checksum in META['sha256'].items():
    SHA['model/'+fn]=checksum
PAD,CLS,SEP=(3,1,2) if KEY=='ltg' else (0,101,102)
def read_data():
    cats, rows = [json.loads(Path('data',file+'.json').read_text()) for file in ('catalog','train_gold')]
    assert len(cats)==50000 and len(rows)==20000 and all(len(q['reviews'])==5 for q in rows)
    return cats, rows

def main():
    for name,sha in SHA.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    print('All data and model hashes match')
    tok=Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    assert [tok.token_to_id(k) for k in ['[PAD]','[CLS]','[SEP]']]==[PAD,CLS,SEP]
    cats, rows=read_data()
    docs=[' '.join(r[k] for k in ('title','store','features','description')).strip() for r in cats]
    queries=[' [SEP] '.join(s['text'] for s in r['reviews']) for r in rows]
    singles=[s['text'] for r in rows for s in r['reviews']]
    sizes=[]
    with open("work/ids.bin","wb") as f:
        for name,texts in [('catalog',docs),('concat',queries),('reviews',singles)]:
            counts=[]; truncated=0
            for j in range(0,len(texts),256):
                enc=tok.encode_batch(texts[j:j+256])
                truncated+=sum(bool(s.overflowing) for s in enc)
                counts.extend(len(s.ids) for s in enc)
                np.asarray([i for s in enc for i in s.ids],dtype=np.int32).tofile(f)
            assert min(counts)>=2 and max(counts)<=512
            print(name,'rows',len(counts),'tokens',sum(counts),'truncated',truncated)
            sizes.extend(counts)
    assert len(sizes)==170000 and Path('work/ids.bin').stat().st_size==4*sum(sizes)
    np.save('work/lengths.npy', np.asarray(sizes,dtype=np.int32))
    print('READY',len(sizes),sum(sizes))

if __name__=='__main__':
    main()
