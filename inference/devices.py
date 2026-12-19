"""Check availability before starting the frozen components."""
from safe import *
import socket,subprocess,traceback
HOME=Path(__file__).resolve().parent
def log(*v):print('FINAL',time.strftime('%H%M%S',time.gmtime()),*v,flush=True)
def error(e):
    print('STOPPED',type(e).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(e.__traceback__)][-10:],getattr(e,'errno',None),flush=True)
def choose():
    guard()
    import torch
    n=torch.cuda.device_count()
    if n==0:raise RuntimeError("Select available CUDA devices before inference")
    return n
