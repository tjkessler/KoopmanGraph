# ruff: noqa
import numpy as np, torch, sys
torch.set_default_dtype(torch.float64); torch.set_num_threads(6)
R=str(__import__("pathlib").Path(__file__).resolve().parents[4])
src=open(str(__import__("pathlib").Path(__file__).parent) + "/pooling.py").read()
exec(src[src.index("def fit"):src.index("print(\"== simulated")])
f=np.load(f"{R}/data/pems07/raw/PEMS07.npz"); v=torch.tensor(f[f.files[0]][...,0]).double(); print("raw",v.shape,v.min().item(),v.max().item(),(v==0).double().mean().item())
D=288; L=12; g=torch.Generator().manual_seed(0); nodes=torch.randperm(v.shape[1],generator=g)[:200]; v=v[:,nodes]; keep=(v[:56*D]>0).double().mean(0)>.98; v=v[:,keep]; print("sensors",v.shape[1])
te0=49*D; test=v[te0-L:te0+7*D]
for days in (1,3,14,42):
    tr=v[te0-days*D:te0]; ob=tr>0; mu=tr[ob].mean(); sd=tr[ob].std(); z=(tr-mu)/sd; zt=(test-mu)/sd
    tod=torch.arange(len(tr))%D
    Z=z.unfold(0,L+1,1); ok=(tr>0).unfold(0,L+1,1).all(-1).all(1); Z=Z[ok]
    A=torch.cat([Z[...,:L],torch.ones_like(Z[...,:1])],-1).transpose(0,1); B=Z[...,L:].transpose(0,1)
    W0=fit(A,B,"shared"); lam=choose(A,B,W0)
    Am,Bm=A.mean(1,keepdim=True),B.mean(1,keepdim=True); Ac=(A-Am)[...,:L]
    sl=torch.linalg.solve(torch.einsum("nmi,nmj->ij",Ac,Ac)+1e-8*torch.eye(L),torch.einsum("nmi,nmj->ij",Ac,B-Bm))
    own=torch.cat([sl.expand(len(A),-1,-1),Bm-Am[...,:L]@sl],1)
    H=zt.unfold(0,L+12,3).transpose(0,1)       # (N,O,L+12)
    raw=test.unfold(0,L+12,3).transpose(0,1)
    # direct multi-step fit (12 separate regressions), shared
    Zd=z.unfold(0,L+12,1); okd=(tr>0).unfold(0,L+12,1).all(-1).all(1); Zd=Zd[okd].flatten(0,1); Ad=torch.cat([Zd[:,:L],torch.ones(len(Zd),1)],1)
    Wd=torch.linalg.lstsq(Ad,Zd[:,L:]).solution
    res=[]
    def score(p): m=raw[...,L:]>0; return (((p*sd+mu)-raw[...,L:]).abs()[m]).mean().item()
    for nm,w in (("shared",W0),("own offset",own),("per node",fit(A,B,1e-6)),("pooled",fit(A,B,lam,W0))):
        h=H[...,:L].clone(); P=[]
        for s in range(12):
            y=torch.cat([h,torch.ones_like(h[...,:1])],-1)@w; P.append(y); h=torch.cat([h[...,1:],y],-1)
        res.append(f"{nm} {score(torch.cat(P,-1)):.2f}")
    res.append(f"shared direct multi-step {score(torch.cat([H[...,:L],torch.ones_like(H[...,:1])],-1)@Wd):.2f}")
    print(f"train {days:2d} d, lam {lam:g}: "+"  ".join(res),flush=True)
