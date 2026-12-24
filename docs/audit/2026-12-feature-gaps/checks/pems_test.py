# ruff: noqa
"""PEMS07 real: neighbour coefficient of AR(1..12)+1 hop, OLS vs instruments, clustered by day; raw vs weekly profile removed; also shuffled node order."""
import numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
R=str(__import__("pathlib").Path(__file__).resolve().parents[4])
f=np.load(f"{R}/data/pems07/raw/PEMS07.npz"); v=torch.tensor(np.asarray(f[f.files[0]][...,0])).double(); T,N=v.shape; D=288
E=torch.load(f"{R}/data/pems07/traffic.pt",weights_only=False)["edge_index"]; a=torch.zeros(N,N); a[E[0],E[1]]=1; a=((a+a.T)>0).double(); a.fill_diagonal_(0); print("edges",int(a.sum()/2),"isolated",int((a.sum(1)==0).sum()))
idx=torch.arange(T)%(7*D); prof=torch.zeros(7*D,N).index_add_(0,idx,v)/torch.zeros(7*D).index_add_(0,idx,torch.ones(T))[:,None]
sd=v.std()
def run(x,A,p,lagiv):
    P=A/A.sum(1,keepdim=True).clamp(min=1); nx=x@P.T
    def rows(off): return torch.stack([y[12-l-off-1+0:T-1-l-off] for y in (x,nx) for l in range(p)],-1)   # t = 12..T-1 target
    d=rows(0); y=x[12:]; q=d.shape[-1]
    n=min(len(d),len(y)); d,y=d[-n:],y[-n:]
    if lagiv:
        off=lagiv; w=torch.stack([z[12-l-off-1+0 if 12-l-off-1>=0 else 0:T-1-l-off] for z in (x,nx) for l in range(p)],-1) if 12-(p-1)-off-1>=0 else None
        if w is None: return None
        w=w[-n:]
    else: w=d
    day=(torch.arange(n)//D); G=int(day.max())+1; Szd=torch.zeros(q,q); Szy=torch.zeros(q)
    for g in range(G): m=day==g; Szd+=torch.einsum("tni,tnj->ij",w[m],d[m]); Szy+=torch.einsum("tni,tn->i",w[m],y[m])
    M=torch.linalg.inv(Szd); b=M@Szy; mid=torch.zeros(q,q)
    for g in range(G): m=day==g; s=torch.einsum("tni,tn->i",w[m],y[m]-d[m]@b); mid+=torch.outer(s,s)
    V=M@mid@M.T; c=torch.zeros(q); c[p:]=1; return (c@b).item(),(c@V@c).item()**.5
g=torch.Generator().manual_seed(0); perm=torch.randperm(N,generator=g); shuf=a[perm][:,perm]
for nm,x in (("raw (global mean removed)",(v-v.mean())/sd),("weekly profile per node removed",(v-prof[idx])/sd)):
    for p in (1,3):
        for gname,A in (("true graph",a),("shuffled nodes",shuf)):
            o=run(x,A,p,0); i=run(x,A,p,p)
            print(f"{nm:32s} lags {p} {gname:15s} sum of neighbour coefs OLS {o[0]:+.3f}+-{1.96*o[1]:.3f}"+(f"   instruments {i[0]:+.3f}+-{1.96*i[1]:.3f}" if i else ""),flush=True)
