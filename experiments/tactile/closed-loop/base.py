from pathlib import Path
import torch as t,sys,numpy as np,base64,io,json,pandas as pd
root=Path(__file__).resolve().parent
src=root.parent
sys.path.insert(0,str(src))
from study import Circuit,Baseline
graph=np.load(io.BytesIO(base64.b64decode((src/'graph.b64').read_text())))['W']
D='cuda'
assert t.cuda.is_available() and '2060' in t.cuda.get_device_name()
print(t.cuda.get_device_name(),t.ones(1,device=D).item(),flush=True)
actions=t.tensor([-.18,0.,.18],device=D)
groups=['familiar','friction','pull','soft']
modes=['bio_train','bio_random','shuffle','mlp','gru']
def uniform(n,a,b):return a+(b-a)*t.rand(n,device=D)
def advance(q,v,k,mu,load,a):
 # Partially track the commanded jaw position over a single tick.
 pos=(q+.65*a).clamp(.20,1.02)
 force=k*pos
 speed=(.55*v+.32*(load-mu*force)).relu()
 return pos,force,speed
def sense(q,v,k,mu,load,a,x,noise):
 force=q*k
 return t.stack([q,force,t.minimum(load,mu*force),v,a,x,load,force*q],-1)+noise
def noise(n):
 return t.randn(n,8,device=D)*t.tensor([.005,.025,.02,.004,0,.005,.025,.03],device=D)
def training(n,seed):
 t.manual_seed(1000+seed)
 count=n;n=20000
 k=uniform(n,3.6,4.6); mu=uniform(n,.65,.85);load=uniform(n,.75,1.95)
 q=uniform(n,.35,.67);v=q*0;x=q*0;hist=[]
 valid=q>0
 for i in range(8):
  a=actions[t.randint(3,(n,),device=D)]
  a=t.where(t.rand(n,device=D)<.45,0.,a)
  q,force,v=advance(q,v,k,mu,load,a)
  valid &= (force<=3.3)&(q<=.94)
  x=x+v
  hist.append(sense(q,v,k,mu,load,a,x,noise(n)))
 _,f,s=advance(q[:,None],v[:,None],k[:,None],mu[:,None],load[:,None],actions)
 ids=t.where(valid & (x<=.65))[0][:count]
 assert len(ids)==count
 return t.stack(hist,1)[ids],t.stack([f,s],2).flatten(1)[ids]
def model(name,seed):
 t.manual_seed(5000+seed)
 net=Circuit(name,graph,seed) if name in modes[:3] else Baseline(name)
 head=t.nn.Linear(96 if name in modes[:3] else 32 if name=='gru' else 64,6)
 if name=='mlp':net.net[-1]=head
 else:net.head=head
 return net.to(D)
def fit(name,seed,X,Y):
 net=model(name,seed)
 opt=t.optim.AdamW(net.parameters(),lr=.004)
 m=X.mean((0,1));sd=X.std((0,1)).clamp_min(.025)
 y=Y.mean(0);sy=Y.std(0).clamp_min(.025)
 xx=(X-m)/sd;yy=(Y-y)/sy
 for _ in range(100):
  opt.zero_grad(set_to_none=True)
  loss=(net(xx)-yy).square().mean()
  loss.backward();opt.step()
 assert t.isfinite(loss)
 net.eval()
 def predict(x):return (net((x-m)/sd)*sy+y).view(-1,3,2)
 return predict
def objects(seed,n):
 t.manual_seed(8000+seed)
 g=t.arange(4,device=D).repeat_interleave(n)
 k=t.where(g==3,uniform(4*n,2.65,3.12),uniform(4*n,3.6,4.6))
 mu=uniform(4*n,.69,.84)
 after=t.where(g==1,uniform(4*n,.43,.55),mu)
 load=uniform(4*n,.76,.95)
 pull=t.where(g==2,uniform(4*n,1.96,2.25),uniform(4*n,1.12,1.38))
 return k,mu,after,load,pull,[noise(4*n) for _ in range(32)]
