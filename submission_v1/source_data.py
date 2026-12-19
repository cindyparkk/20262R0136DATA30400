"""Private offline official split. Check labels are absent and retain input order."""
from pathlib import Path
import hashlib,json
import numpy as np
S=Path(__file__).resolve().parent
CACHE=S/'cache'
ROOT=S.parent
RR=ROOT/'rerank_v1'
FT=ROOT/'finetune_v1'
N=19858
QUERY_SHA='3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8'
def read(p):return json.loads(p.read_text())
def queries():
    path=S/'data/test_queries.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==QUERY_SHA
    rows=read(path)
    assert len(rows)==len(set(x['query_id'] for x in rows))==N
    assert all(len(x['reviews'])==5 and 'item_id' not in x for x in rows)
    return rows
def catalog():
    f=ROOT/'data/catalog.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==read(FT/'split.json')['input_hash']['data/catalog.json']
    items=read(f)
    assert len(items)==len(set(p['item_id'] for p in items))==50000
    return items
