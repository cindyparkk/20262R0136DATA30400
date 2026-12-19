"""Run the final CPU ranker in a fresh process. No test features need disk space."""
from devices import *
class Stream:
    # NumPy uses seek-based I/O for regular files. The subprocess uses a pipe.
    def __init__(self,fp):self.fp=fp
    def read(self,n=-1):return self.fp.read(n)
    def write(self,data):return self.fp.write(data)

KEYS=['word','bm25','char4','mlm','dlm','ltg','nomic']
VECS=KEYS[3:]

def finish(test,ranks,vectors,cand,rr,scores,view,tax):
    items=[ranks[k] for k in KEYS]+[vectors[k] for k in VECS]+[cand,rr,scores,view,tax]
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    with subprocess.Popen([sys.executable,'-u','-B','-X','faulthandler',str(Path(__file__).resolve())],
                          stdin=subprocess.PIPE,env=env,cwd=HOME) as p:
        for a in items:
            np.lib.format.write_array(Stream(p.stdin),a,allow_pickle=False)
        p.stdin.close()
        status=p.wait()
    log('cpu_worker',status)
    assert status==0 and (HOME/'2025320572_final.csv').is_file()

def rank():
    def read():return np.lib.format.read_array(Stream(sys.stdin.buffer),allow_pickle=False)
    ranks={k:read() for k in KEYS}
    vecs={k:read() for k in VECS}
    ranks['multi']=None
    more=[read() for _ in range(5)]
    assert sys.stdin.buffer.read(1)==b''
    from export_1 import finish as run,queries
    log('cpu_received',len(more[0]))
    run(queries(),ranks,vecs,*more)

if __name__=='__main__':
    try:rank()
    except BaseException as e:error(e);sys.exit(1)
