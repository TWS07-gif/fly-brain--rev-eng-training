import csv,numpy as np
from simulate import *
d=dataset()
assert len(set(train+val+test))==17
p=np.load('predictions.npz')
y=p['labels'].astype(bool)
assert np.array_equal(y,np.concatenate([a for _,a in d[11:]]))
rows=list(csv.DictReader(open('results.csv')))
assert len(rows)==55
def auc(y,x):
    delta=x[y,None]-x[~y]
    return (delta>0).mean()+0.5*(delta==0).mean()
for row in rows:
    x=p[row['model']+row['seed']]
    assert np.isfinite(x).all()
    assert abs(auc(y,x)-float(row['auc']))<1e-6
    assert abs(((x>=.5)==y).mean()-float(row['accuracy']))<1e-6
    assert abs(np.mean([auc(a,b) for a,b in zip(np.split(y,6),np.split(x,6))])-float(row['macro_auc']))<1e-6
for i in range(1,4):
    assert np.array_equal(np.load('spikes0.npy')[:,:,:64],np.load(f'spikes{i}.npy')[:,:,:64])
for name in dict.fromkeys(r['model'] for r in rows):
    block=[r for r in rows if r['model']==name]
    print(name,block[0]['parameters'],*[round(np.mean([float(r[k]) for r in block]),4) for k in ['auc','macro_auc','accuracy']])
