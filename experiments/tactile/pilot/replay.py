import json
from pathlib import Path
from simulate import *
p=np.load('predictions.npz')
z=np.load('spikes0.npy')[1824:].astype(int)
pred=np.stack([[p[m+str(i)] for i in range(5)] for m in ['Transformer','Hybrid','MLP','Spikes']],axis=-1).transpose(1,2,0)
# Reproduce hidden states from the simulator's seeded draws without changing it.
traces=[]
for j,(mu,k) in enumerate(test):
    r=np.random.default_rng(915+j)
    rows=[]
    while len(rows)<192:
        jaw=r.uniform(1,3,(512,1))
        f=r.uniform(.27,.73,(512,2))
        normal=jaw*np.column_stack([f,1-f])
        K=k*r.uniform(.8,1.2,normal.shape)
        v=r.uniform(3,14,(512,1))
        d=r.uniform(0,1.6,(512,1))+v*np.arange(0,61,5)*.001
        cap=mu*normal
        shear=np.minimum(d[:,:,None]*K[:,None],cap[:,None])
        x=np.concatenate([np.broadcast_to(normal[:,None],shear[:,:8].shape),shear[:,:8]],2)
        x+=r.normal(0,.025,x.shape)
        for i in np.where(~(shear[:,7]>=cap).all(1))[0]:
            rows.append((x[i],shear[i]/cap[i],d[i]))
    X,R,D=map(np.array,zip(*rows[:192]))
    assert np.allclose(X,dataset()[11+j][0])
    for i in range(192):
        n=j*192+i
        assert (R[i,-1]>=1).all()==p['labels'][n]
        traces.append(dict(mu=mu,k=k,r=(1000*R[i]).astype(int).tolist(),d=D[i].round(4).tolist(),x=X[i].round(4).tolist(),s=z[n].tolist(),a=pred[n].astype(float).tolist(),y=int(p['labels'][n])))
Path('Slip-replay.html').write_text(Path('template.html').read_text(encoding='utf-8').replace('DATA_HERE',json.dumps(traces,separators=(',',':'))), encoding='utf-8')
