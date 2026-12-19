"""Build unlabeled tokenizer inputs. No model training, no network calls."""
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

SHA = {
    "data/catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "data/train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
    "model/config.json": "53adc51a6b5b938e55f2e789f7059028aa452c19f790106353a5e05f2ecdb24f",
    "model/model.safetensors": "9acacdb7c24a8eac0fc7c11b00c4a2e7986a49aacbd40c9b30ae12b2763ead19",
    "model/tokenizer.json":"d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model/configuration_hf_nomic_bert.py":"f7871694b8de3d3df4ac6640313d5799ce323261a0fb90c5cc567ecc34a0039e",
    "model/modeling_hf_nomic_bert.py":"3b24a366c4cc31b869466ccfb7bbb8879e138c97f8de06c83d4fa1e31a21f149",
}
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
    tok.enable_truncation(max_length=2048)
    assert [tok.token_to_id(k) for k in ['[PAD]','[CLS]','[SEP]']]==[0,101,102]
    cats, rows=read_data()
    docs=[' '.join(r[k] for k in ('title','store','features','description')).strip() for r in cats]
    queries=[' [SEP] '.join(s['text'] for s in r['reviews']) for r in rows]
    singles=[s['text'] for r in rows for s in r['reviews']]
    sizes=[]
    with open("work/ids.bin","wb") as f:
        for name,texts in [('catalog',docs),('concat',queries),('reviews',singles)]:
            counts=[]
            for j in range(0,len(texts),256):
                enc=tok.encode_batch(texts[j:j+256])
                counts.extend(len(s.ids) for s in enc)
                np.asarray([i for s in enc for i in s.ids],dtype=np.int32).tofile(f)
            assert min(counts)>=2 and max(counts)<=2048
            print(name,'rows',len(counts),'tokens',sum(counts),'at_limit', sum(x==2048 for x in counts))
            sizes.extend(counts)
    assert len(sizes)==170000 and Path('work/ids.bin').stat().st_size==4*sum(sizes)
    np.save('work/lengths.npy', np.asarray(sizes,dtype=np.int32))
    print('READY',len(sizes),sum(sizes))

if __name__=='__main__':
    main()
