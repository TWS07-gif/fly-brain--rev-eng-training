from simulate import *
import torch, csv
from torch import nn
torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
d=dataset()
X,Y=[torch.tensor(np.concatenate(a),dtype=torch.float32,device=device) for a in zip(*d)]
A,B=1440,1824
class Seq(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.gru=kind=='GRU'
        if self.gru: self.net=nn.GRU(8,32,batch_first=True)
        else:
            self.proj=nn.Linear(8,16)
            self.pos=nn.Parameter(.1*torch.randn(1,8,16))
            self.net=nn.TransformerEncoderLayer(16,4,80,dropout=0.,batch_first=True)
        self.head=nn.Linear(32 if self.gru else 16,1)
    def forward(self,x):
        z=self.net(x)[0] if self.gru else self.net(self.proj(x)+self.pos)
        return self.head(z[:,-1])
def auc(y,p):
    u,inv,c=p.unique(sorted=True,return_inverse=True,return_counts=True)
    rank=(c.cumsum(0)-(c-1)/2)[inv]
    n=y.sum()
    return float(((rank*y).sum()-n*(n+1)/2)/(n*(len(y)-n)))
def fit(kind,x,seed):
    x=(x-x[:A].mean(0))/x[:A].std(0).clamp_min(.001)
    torch.manual_seed(seed)
    if kind in ['GRU','Transformer']: model=Seq(kind)
    else:
        x=x.flatten(1)
        h=42 if kind=="Narrow" else 4200//(x.size(1)+2)
        model=nn.Sequential(nn.Linear(x.size(1),h),nn.ReLU(),nn.Linear(h,1))
    model=model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    loss=nn.BCEWithLogitsLoss()
    best=1e9
    gen=torch.Generator().manual_seed(seed)
    for epoch in range(30):
        model.train()
        for i in torch.randperm(A,generator=gen).split(128):
            i=i.to(device)
            opt.zero_grad()
            l=loss(model(x[i]).flatten(),Y[i])
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v=float(loss(model(x[A:B]).flatten(),Y[A:B]))
            if v<best:
                best=v
                state={k:t.clone() for k,t in model.state_dict().items()}
                e=epoch+1
    model.load_state_dict(state)
    with torch.no_grad(): p=model(x[B:]).flatten().sigmoid()
    y=Y[B:]
    scores=[auc(a,b) for a,b in zip(y.split(192),p.split(192))]
    return [kind,seed,sum(t.numel() for t in model.parameters()),e,auc(y,p),np.mean(scores),float(((p>=.5)==y).float().mean()),*scores],p.cpu().numpy()
features=dict(MLP=X,GRU=X,Transformer=X)
for i in range(4):
    z=torch.tensor(np.load('spikes%d.npy'%i),device=device)
    if not i:
        features['Spikes']=torch.cat([z[:,:,:64].reshape(len(z),8,8,8).mean(2).flatten(1),z[:,:,64:].sum(1)],1)
        features['InputOnly']=features['Spikes'][:,:64]
        features['Downstream']=z[:,:,64:].sum(1)
        features['Narrow']=X
    features['Shuffle%d'%i if i else 'Hybrid']=torch.cat([X.flatten(1),z[:,:,64:].sum(1)],1)
pred={'labels':Y[B:].cpu().numpy()}
with open('results.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['model','seed','parameters','epoch','auc','macro_auc','accuracy',*map(str,test)])
    for kind,x in features.items():
        rows=[]
        for seed in range(5):
            row,pred[kind+str(seed)]=fit(kind,x,seed)
            rows.append(row[4:7])
            w.writerow(row)
        f.flush()
        print(kind,np.mean(rows,0),np.std(rows,0))
np.savez('predictions.npz',**pred)
