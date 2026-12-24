# ruff: noqa
"""Shared vs per-node vs partially pooled least squares (node coefficients shrunk to the shared ones)."""
import torch, statistics as st, sys
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
R=str(__import__("pathlib").Path(__file__).resolve().parents[4])
def fit(A,B,pen,W0=None):            # A (N,M,p) B (N,M,q); per-node ridge toward W0
    G=A.transpose(1,2)@A; C=A.transpose(1,2)@B
    if pen=="shared": return torch.linalg.solve(G.sum(0)+1e-8*torch.eye(G.shape[-1])*G.sum(0).trace()/G.shape[-1],C.sum(0)).expand(len(A),-1,-1)
    s=(G.sum(0).diagonal()/len(A)/A.shape[1])          # feature variance, per sample
    P=torch.diag(s)*pen
    return torch.linalg.solve(G+P,C+(P@W0 if W0 is not None else 0))
def choose(A,B,W0,grid=(1e-3,.1,1,10,100,1e3,1e4,1e5)):    # blocked holdout: last 25% of each node's rows
    k=int(.75*A.shape[1]); Ws=fit(A[:,:k],B[:,:k],"shared")
    err=[((A[:,k:]@fit(A[:,:k],B[:,:k],l,Ws)-B[:,k:])**2).mean().item() for l in grid]
    return grid[min(range(len(grid)),key=lambda i:err[i])]
print("== simulated linear networks, 40 nodes, unequal node rules, 2% noise in dynamics; one-step error excess over truth")
for spread in (0.,.1,.3):
  for T in (10,40,200):
    res={k:[] for k in("shared","per node","pooled")}
    for seed in range(10):
        torch.manual_seed(seed); N=40
        a=(torch.rand(N,N)<.1).double(); a=((a+a.T)>0).double(); a.fill_diagonal_(0); a[range(N),[(i+1)%N for i in range(N)]]=1; a=((a+a.T)>0).double(); P=a/a.sum(1,keepdim=True)
        Ks=.9*torch.tensor([[.92,-.38],[.38,.92]]); Kn=.1*torch.tensor([[1.,0],[0,1.]])
        W=torch.cat([Ks.T,Kn.T])[None]*(1+spread*torch.randn(N,4,2))
        blk=torch.zeros(2*N,2*N)
        for i in range(N):
            for j in range(N):
                blk[2*i:2*i+2,2*j:2*j+2]=(W[i if W.shape[0]>1 else 0][:2].T if i==j else 0)+P[i,j]*W[i if W.shape[0]>1 else 0][2:].T
        rho=torch.linalg.eigvals(blk).abs().max(); W=W*min(1.,.97/float(rho))
        x=torch.randn(N,2); X=[x]
        def feat(x): return torch.cat([x,P@x],-1)
        ok=True
        for _ in range(T+100):
            x=(feat(x)[:,None]@W)[:,0]+.05*torch.randn(N,2); X.append(x)
        X=torch.stack(X)
        if not X.isfinite().all() or X.abs().max()>1e3: continue
        F=torch.stack([feat(v) for v in X]).transpose(0,1); Y=X.transpose(0,1)
        A,B=F[:,:T],Y[:,1:T+1]; At=F[:,T:-1]; true=At@W
        W0=fit(A,B,"shared")
        lam=choose(A,B,W0)
        for k,w in {"shared":W0,"per node":fit(A,B,1e-6),"pooled":fit(A,B,lam,W0)}.items(): res[k].append((((At@w-true)**2).mean()/(true**2).mean()).item())
    print(f"spread {spread:.1f} T={T:3d} n={len(res['shared'])} "+"  ".join(f"{k} {st.median(v):.2e}" for k,v in res.items()))

print("== real speeds, 12 lags, recursive 12-step forecast MAE (mph); train = first k steps, test = last 96 steps of one day")
for name in ("metr_la","pems_bay"):
    d=torch.load(f"{R}/data/{name}/traffic.pt",weights_only=False,map_location="cpu"); v=d["speeds"][...,0].double()
    obs=v>0; mu=(v*obs).sum()/obs.sum(); sd=v[obs].std(); z=torch.where(obs,(v-mu)/sd,torch.zeros_like(v)); L=12
    for k in (48,96,192):
        tr=z[192-k:192]; Z=tr.unfold(0,L+1,1)                # (M,N,L+1)
        A=torch.cat([Z[...,:L],torch.ones_like(Z[...,:1])],-1).transpose(0,1); B=Z[...,L:].transpose(0,1)
        W0=fit(A,B,"shared"); lam=choose(A,B,W0)
        out=[]
        for nm,w in {"shared":W0,"per node":fit(A,B,1e-3),"per-node offset":None,"pooled":fit(A,B,lam,W0)}.items():
            if w is None:   # shared slopes, own intercept (within transform)
                Am,Bm=A.mean(1,keepdim=True),B.mean(1,keepdim=True); Ac=(A-Am)[...,:L]; sl=torch.linalg.solve(torch.einsum("nmi,nmj->ij",Ac,Ac)+1e-6*torch.eye(L),torch.einsum("nmi,nmj->ij",Ac,B-Bm))
                w=torch.cat([sl.expand(len(A),-1,-1),Bm-Am[...,:L]@sl],1)
            E=[];
            for t0 in range(192,288-12,3):
                h=z[t0-L:t0].T
                for s_ in range(12):
                    y=(torch.cat([h,torch.ones_like(h[:,:1])],-1)[:,None]@w)[:,0]; h=torch.cat([h[:,1:],y],1)
                    m=obs[t0+s_]; E.append(((y[:,0]-z[t0+s_]).abs()*sd)[m])
            out.append(f"{nm} {torch.cat(E).mean():.2f}")
        print(name,f"train steps {k:3d} lam {lam:g}  "+"  ".join(out))
