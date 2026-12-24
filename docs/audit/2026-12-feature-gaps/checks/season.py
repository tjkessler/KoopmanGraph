# ruff: noqa
"""Independent check: PEMS07 raw, 883 sensors, 60/20/20 in time, 12 in -> 12 out, MAE on nonzero targets, recursive shared AR(12)."""
import numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(6)
R=str(__import__("pathlib").Path(__file__).resolve().parents[4])
f=np.load(f"{R}/data/pems07/raw/PEMS07.npz"); v=torch.tensor(np.asarray(f[f.files[0]][...,0])).double(); T,N=v.shape; D=288; L=12
tr=int(.6*T); te=int(.8*T); obs=v>0
def profile(period):
    idx=torch.arange(T)%period; s=torch.zeros(period,N).index_add_(0,idx[:tr],v[:tr]*obs[:tr]); c=torch.zeros(period,N).index_add_(0,idx[:tr],obs[:tr].double())
    m=(v[:tr]*obs[:tr]).sum(0)/obs[:tr].sum(0); return torch.where(c>0,s/c.clamp(min=1),m)[idx]
g=(v[:tr][obs[:tr]]).mean()
base={"none (global mean)":torch.full_like(v,g),"node mean":((v[:tr]*obs[:tr]).sum(0)/obs[:tr].sum(0)).expand(T,-1),"time of day per node":profile(D),"time of week per node":profile(7*D),"time of week, one profile for all nodes":profile(7*D).mean(1,keepdim=True).expand(-1,N)}
o=torch.arange(te,T-12+1,3)
for nm,b_ in base.items():
    r=torch.where(obs,v-b_,torch.zeros_like(v)); G=torch.zeros(L+1,L+1); C=torch.zeros(L+1)
    for n in range(0,N,64):
        W=r[:tr,n:n+64].unfold(0,L+1,1); ok=obs[:tr,n:n+64].unfold(0,L+1,1).all(-1); W=W[ok]; A=torch.cat([W[:,:L],torch.ones(len(W),1)],1); G+=A.T@A; C+=A.T@W[:,L]
    w=torch.linalg.solve(G+1e-8*G.trace()*torch.eye(L+1),C)
    h=torch.stack([r[o-L+i] for i in range(L)],-1); e=0; c=0; e0=0
    for s in range(12):
        y=h@w[:L]+w[L]; h=torch.cat([h[...,1:],y[...,None]],-1); t=v[o+s]; m=t>0; e+=((y+b_[o+s]-t).abs()*m).sum(); e0+=((b_[o+s]-t).abs()*m).sum(); c+=m.sum()
    print(f"{nm:42s} AR(12) MAE {e/c:.2f}   profile alone {e0/c:.2f}",flush=True)
