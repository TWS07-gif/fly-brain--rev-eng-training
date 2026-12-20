import numpy as np
# Two jaws, two elastic friction patches per jaw. Constant imposed pull.
def simulate(mu,k,n,seed):
    r=np.random.default_rng(seed)
    data=[]
    while sum(len(y) for _,y in data)<n:
        jaw=r.uniform(1,3,(512,1))
        frac=r.uniform(.27,.73,(512,2))
        N=jaw*np.column_stack([frac,1-frac])
        K=k*r.uniform(.8,1.2,N.shape) # N/mm
        limit=mu*N
        speed=r.uniform(3,14,(512,1)) # mm/s
        start=r.uniform(0,1.6,(512,1))
        t=np.arange(0,61,5)*.001
        displacement=start+speed*t
        shear=np.minimum(displacement[:,:,None]*K[:,None],limit[:,None])
        sliding=(shear>=limit[:,None]).all(2)
        # Last observation at 35 ms. Forecast full sliding by 60 ms.
        valid=~sliding[:,7]
        x=np.concatenate([np.broadcast_to(N[:,None],shear[:,:8].shape),shear[:,:8]],2)
        x=x+r.normal(0,.025,x.shape)
        data.append((x[valid],sliding[valid,-1]))
    return [np.concatenate(z)[:n] for z in zip(*data)]
train=[(m,k) for m in [.35,.55,.75] for k in [.7,1.1,1.5]]
val=[(.45,.9),(.65,1.3)]
test=[(.4,1.4),(.6,.8),(.7,1.2),(.3,1.),(.85,1.6),(.5,1.7)]
def dataset():
    return [simulate(*pair,160 if i<9 else 192,904+i) for i,pair in enumerate(train+val+test)]
