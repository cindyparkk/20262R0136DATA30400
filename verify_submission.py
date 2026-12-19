"""Run after download against the unmodified course files, verifying all 19858 predictions."""
from pathlib import Path
import hashlib,csv,json,sys
def verify(data,file):
    test=json.loads((data/'test_queries.json').read_text(encoding='utf-8'))
    catalog=json.loads((data/'catalog.json').read_text(encoding='utf-8'))
    ids=[entry['query_id'] for entry in test]
    candidates={p['item_id'] for p in catalog}
    assert len(ids)==len(set(ids))==19858
    assert len(candidates)==len(catalog)==50000
    header=['query_id']+[f'item_id_{j}' for j in range(1,11)]
    with file.open('r',encoding='utf-8',newline='') as fp:
        reader=csv.DictReader(fp,strict=True)
        assert reader.fieldnames==header
        results=list(reader)
    assert len(results)==len(test)
    assert [row['query_id'] for row in results]==ids
    for j,row in enumerate(results):
        assert list(row)==header,j
        predicted=[row[f'item_id_{k}'] for k in range(1,11)]
        assert len(set(predicted))==10 and set(predicted)<=candidates,j
    print('PASS',len(results),'queries, original order,',len(header),'columns,',10*len(results),'valid candidate slots')
    print('SHA256',hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=='__main__': verify(Path(sys.argv[1]),Path(sys.argv[2]))
