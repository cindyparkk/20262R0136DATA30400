"""Download only the public original MLM checkpoint, never send input data."""
from pathlib import Path
import hashlib
import urllib.request
from prepare import SHA

REVISION='7710840340a098cfb869c4f65e87cf2b1b70caca'
def main():
    Path('model').mkdir(exist_ok=True)
    for file,want in SHA.items():
        if not file.startswith('model/'):
            continue
        path=Path(file)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=want:
                raise RuntimeError('Existing file has a different digest: '+file)
            continue
        stage=path.with_suffix(path.suffix+'.part')
        h=hashlib.sha256()
        url=f'https://huggingface.co/nomic-ai/nomic-bert-2048/resolve/{REVISION}/{path.name}'
        with urllib.request.urlopen(url,timeout=90) as r,stage.open('wb') as output:
            for chunk in iter(lambda:r.read(1024*1024),b''):
                output.write(chunk)
                h.update(chunk)
        if h.hexdigest()!=want:
            raise ValueError('Digest mismatch: '+file)
        stage.replace(path)
        print(path.name,h.hexdigest())
if __name__=='__main__':
    main()
