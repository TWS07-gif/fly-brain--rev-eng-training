from base import *
smoke='--smoke' in sys.argv
out=root/('smoke' if smoke else 'results')
out.mkdir()
def plan(pred,h,depth):
 n=len(h)
 cost=h.new_zeros(n,1)
 for j in range(depth):
  p=pred(h)
  f=p[:,:,0];s=p[:,:,1].relu()
  z=h[:,-1]
  q=z[:,0,None]+.65*actions
  step=s+.012*f+.009*(actions!=0)+3*(f-3.05).relu()+10*(q>.90)
  cost=(cost.reshape(-1,1)+(.9**j)*step).reshape(n,-1)
  if j+1==depth:break
  # Only measured values and predictions, no true friction, load or future sensor noise.
  q=q.clamp(.20,1.02)
  load=z[:,6,None].expand_as(q)
  shear=t.minimum(load,z[:,2,None]*f/z[:,1,None].clamp_min(.1))
  frame=t.stack([q,f,shear,s,actions.expand_as(q),z[:,5,None]+s,load,f*q],2)
  h=t.cat([h[:,None,1:].expand(-1,3,-1,-1),frame[:,:,None]],2).reshape(-1,8,8)
 return actions[cost.argmin(1)//(3**(depth-1))]
@t.no_grad()
def test(pred,obj,depth):
 k,mu,after,load,pull,noises=obj
 n=len(k);dup=lambda a:a.repeat(2)
 after=t.cat([after,mu]);pull=t.cat([pull,load])
 k,mu,load=map(dup,[k,mu,load])
 q=k*0+.54;v=q*0;x=q*0;a=q*0;fail=q*0;last=q*0;wait=q[:n]*0+6
 hist=[sense(q,v,k,mu,load,a,x,z.repeat(2,1)) for z in noises[:8]]
 trace=[]
 for i in range(24):
  if i==4:mu,load=after,pull
  active=fail==0
  a=plan(pred,t.stack(hist,1),depth)
  if 5<=i<=9:
   wait=t.where((wait==6)&active[:n]&active[n:]&(a[:n]>a[n:]),i-4.,wait)
  pos,force,speed=advance(q,v,k,mu,load,a)
  q=t.where(active,pos,q);v=t.where(active,speed,v);x+=v*active
  fail=t.where(active & (x>.65),1.,fail)
  fail=t.where(active & ((q*k>3.3)|(q>.94)),2.,fail)
  if i>=4:last=t.where(v>.012,i-4.,last)
  hist=hist[1:]+[sense(q,v,k,mu,load,a,x,noises[i+8].repeat(2,1))]
  trace.append(t.stack([q[:n],v[:n],x[:n],a[:n],fail[:n],a[n:]],1))
 held=fail[:n]==0
 vals=t.stack([held,(fail[:n]==1),(fail[:n]==2),held&(last[:n]<5),wait==1,wait<=5,wait],1)
 assert t.isfinite(t.stack(trace)).all()
 return vals.cpu().numpy(),t.stack(trace).cpu().numpy()
models=['bio_train','gru','bio_random']
for seed in range(1 if smoke else 10):
 X,Y=training(1440,seed)
 count=32 if smoke else 256
 obj=objects(seed,count)
 rows=[]
 for size in ([25] if smoke else [25,100,500,1440]):
  for name in models:
   pred=fit(name,seed,X[:size],Y[:size])
   for depth in [1,3]:
    vals,tr=test(pred,obj,depth)
    if seed==0 and size==100:np.savez_compressed(out/f'{name}{depth}.npz',trace=tr)
    d=pd.DataFrame(vals,columns='held drop damage fast immediate reacted capped_wait'.split())
    d['model']=name;d['size']=size;d['depth']=depth;d['seed']=seed
    d['group']=np.repeat(groups,count);d['object']=np.arange(len(d))
    rows.append(d)
  print(seed,size,flush=True)
 pd.concat(rows).to_csv(out/f'seed{seed}.csv.gz',index=False)
(out/'config.json').write_text(json.dumps(dict(device=t.cuda.get_device_name(),cuda=t.version.cuda,torch=t.__version__,models=models,updates=100,count_per_group=count,seeds=seed+1,depth=[1,3],discount=.9),indent=2))
