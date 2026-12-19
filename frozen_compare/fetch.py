"""Fetch only explicitly allow-listed public checkpoint files before offline inference."""
import hashlib,json,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

def get_model(pair):
    key,record=pair
    d=Path(key,'model')
    d.mkdir(exist_ok=True,parents=True)
    for file,sha in record['sha256'].items():
        p=d/file
        if not p.exists():
            tmp=d/(file+'.part')
            url="https://huggingface.co/{}/resolve/{}/{}".format(record['repo'],record['rev'],file)
            with urlopen(url,timeout=120) as r, tmp.open('wb') as f:
                copyfileobj(r,f,1024*1024)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha:
                raise ValueError((key,file,'hash mismatch'))
            tmp.replace(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        print(key,file,p.stat().st_size,'OK',flush=True)
    (d/'__init__.py').touch()
if __name__=='__main__':
    os.umask(0o077)
    manifest=json.loads(Path('manifest.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get_model,manifest.items()))
