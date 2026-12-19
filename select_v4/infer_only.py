"""Isolate preprocessing at inference using each original retrieval checkpoint."""
from fit import *
from other import views
from rankers import OUT,write
@torch.no_grad()
def run():
    name=sys.argv[1];assert name in ['mlm','dlm','ltg']
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',0))
    home=v1.ROOT/'runs'/name
    assert sha(home/'best.pt')==read(home/'result.json')['checkpoint_sha256']
    net=encoder(name)
    net.load_state_dict(torch.load(home/'best.pt',map_location='cpu',weights_only=True),strict=True)
    net=net.cuda().eval();cat=torch.from_numpy(np.load(home/'best_catalog.npy')).cuda()
    report={}
    for k in ['valid','test']:
        x,l=views(k,name)
        z=encode_rows(net,x,l,np.arange(2000),0,1,3072 if name=='ltg' else 6144)
        pred,report[k]=retrieve(z,cat,split(k)['target'])
        np.save(ROOT/'cache'/f'{name}_{k}_inferonly.npy',pred)
    write(OUT/f'inference_only_{name}.json',report)
    print('DONE',name,report,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':run()
