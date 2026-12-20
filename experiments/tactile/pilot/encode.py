from circuit import *
from simulate import dataset
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)
X=torch.tensor(np.concatenate([x for x,y in dataset()]),dtype=torch.float,device=device)
W=torch.tensor(np.load('graph.npz')['W'],device=device)
@torch.no_grad()
def run(w):
    torch.manual_seed(780)
    result=[]
    for x in X.split(192):
        model=TorchModel(len(x),96,DT,MODEL_PARAMS,w,exc_indices=torch.arange(64),device=device)
        state=model.state_init()
        bins=[]
        for frame in x.unbind(1):
            rates=torch.zeros(len(x),96,device=device)
            rates[:,:64]=(frame/torch.tensor([2.]*4+[1.3]*4,device=device)*300).clamp(0,350).repeat(1,8)
            spikes=torch.zeros_like(rates)
            for _ in range(50):
                state=model(rates,*state)
                spikes+=state[2]
            bins.append(spikes)
        result.append(torch.stack(bins,1))
    z=torch.cat(result)
    print('spikes per bin',z[:,:,:64].mean(),z[:,:,64:].mean(),'active downstream', (z[:,:,64:].sum((0,1))>0).sum())
    return z.cpu().numpy()
for seed in [0,1,2,3]:
    w=W.clone()
    if seed:
        torch.manual_seed(seed)
        # Permute source identities independently per target within each block
        for block in [w[:,:64],w[:,64:]]:
            block.copy_(block.gather(1,torch.rand_like(block).argsort(1)))
    np.save('spikes%d.npy'%seed,run(w))
