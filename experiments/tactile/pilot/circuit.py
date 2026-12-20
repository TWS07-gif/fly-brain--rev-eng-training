import sys,json,re,ast
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
root = Path(__file__).resolve().parents[3]
if not (root/'code/run_pytorch.py').is_file():
    root = Path('upstream')
sys.path.insert(0,str(root/'code'))
from run_pytorch import TorchModel, MODEL_PARAMS, DT
import torch
torch.set_num_threads(2)
def graph():
    nb=json.loads((root/'code/paper-phil-drosophila/figures.ipynb').read_text(encoding='utf-8'))
    src='\n'.join(''.join(c['source']) for c in nb['cells'])
    ids=set(sum([ast.literal_eval(re.search('neu_JON_'+g+r'\s*=\s*(\[[^\]]+\])',src)[1]) for g in ['CE','F','D_m']],[]))
    table=pq.read_table(root/'data/2025_Connectivity_783.parquet',columns=['Presynaptic_ID','Postsynaptic_ID','Excitatory x Connectivity'])
    a,b,w=[c.to_numpy() for c in table.columns]
    from collections import Counter
    mask=np.isin(a,list(ids)) & ~np.isin(b,list(ids)) & (w>0)
    def top(x,y,k):
        d=Counter()
        for i,j in zip(x,y): d[int(i)]+=int(j)
        return [i for i,_ in d.most_common(k)]
    out=top(b[mask],w[mask],32)
    m=mask & np.isin(b,out)
    inp=top(a[m],w[m],64)
    assert len(inp)==64
    nodes=inp+out
    idx={i:j for j,i in enumerate(nodes)}
    keep=np.isin(a,nodes)&np.isin(b,nodes)
    W=torch.zeros(96,96)
    for i,j,k in zip(a[keep],b[keep],w[keep]): W[idx[j],idx[i]]+=int(k)
    print(len(ids),'candidate JONs',W.count_nonzero().item(),'edges',W.min(),W.max())
    np.savez('graph.npz',nodes=nodes,W=W.numpy())
if __name__=='__main__': graph()
