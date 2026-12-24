# ruff: noqa
"""Rules for missing neighbours in the shared regression. Error of K_nbr (relative), median over seeds."""
import torch, statistics as st
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
def graph(N,seed):
    g=torch.Generator().manual_seed(seed); a=(torch.rand(N,N,generator=g)<3/N).double(); a=((a+a.T)>0).double(); r=torch.arange(N); a[r,(r+1)%N]=1; a[(r+1)%N,r]=1; a.fill_diagonal_(0); return a
def filt(a,kind):
    d=a.sum(1)
    return {"laplacian":torch.diag(d)-a,"random_walk":a/d[:,None],"symmetric":a/(d[:,None]*d[None]).sqrt()}[kind]
def solve(D,Y): return torch.linalg.lstsq(D,Y,driver="gelsd").solution.T
def interp(X,m):
    T,N,F=X.shape; out=X.clone(); t=torch.arange(T)
    idx=torch.where(m,t[:,None],-1).cummax(0).values; nxt=torch.where(m,t[:,None],10**9).flip(0).cummin(0).values.flip(0)
    for n in range(N):
        for k in range(T):
            if not m[k,n]:
                a,b=int(idx[k,n]),int(nxt[k,n])
                if a>=0 and b<T: w=(k-a)/(b-a); out[k,n]=(1-w)*X[a,n]+w*X[b,n]
                elif a>=0: out[k,n]=X[a,n]
                elif b<T: out[k,n]=X[b,n]
    return out
def ffill(X,m):
    idx=torch.where(m,torch.arange(len(X))[:,None],-1).cummax(0).values.clamp(min=0); return torch.gather(X,0,idx[...,None].expand_as(X))
def run(kind,noise,forced,miss,seed,N=40,T=40):
    torch.manual_seed(seed); a=graph(N,seed); P=filt(a,kind); c=.02 if kind=="laplacian" else -.2
    R=.95*torch.tensor([[.92,-.38],[.38,.92]]); Ks=R if kind=="laplacian" else R-.2*torch.eye(2); Kn=(-c if kind=="laplacian" else .2)*torch.eye(2) *(1 if kind!="laplacian" else 1)
    x=torch.randn(N,2); X=[x]
    for _ in range(T-1): x=x@Ks.T+P@x@Kn.T+forced*torch.randn(N,2); X.append(x)
    X=torch.stack(X); X=X+noise*X.std()*torch.randn_like(X); m=torch.rand(T,N)>miss; own=m[:-1]&m[1:]
    out={}
    def err(K): return ((K[:,2:]-Kn).norm()/Kn.norm()).item()
    def fit(Z,keep): D=torch.cat([Z[:-1],P@Z[:-1]],-1); return solve(D[keep],X[1:][keep])
    out["ffill (today)"]=err(fit(ffill(X,m),own))
    I=interp(X,m); out["interpolate"]=err(fit(I,own))
    comp=own&~((P!=0).double()@(~m[:-1]).double().T>0).T; out["complete rows"]=err(fit(X,comp)) if comp.sum()>8 else float("nan"); out["n"]=float(comp.double().mean())
    if kind=="random_walk":
        w=(a@m[:-1].double().T).T; ok=own&(w>0); A=torch.einsum("ij,tjf->tif",a,X[:-1]*m[:-1,:,None])/w.clamp(min=1)[...,None]
        out["reweight"]=err(solve(torch.cat([X[:-1],A],-1)[ok],X[1:][ok]))
    def wls(Z,V):
        """V: per-row flag complete. Rows with interpolated neighbours are down-weighted by how much worse the complete-row fit explains them."""
        D=torch.cat([Z[:-1],P@Z[:-1]],-1)[own]; Y=X[1:][own]; c=V[own]; p=D.shape[1]
        if c.sum()<3*p: return solve(D,Y)
        w=torch.ones(len(D))
        for _ in range(2):
            K=solve(D[c],Y[c]) if _==0 else K; R=(Y-D@K.T)**2; sc=R[c].sum(0)/max(1,int(c.sum())-(p if _==0 else 0)); si=R[~c].mean(0) if (~c).any() else sc
            tiny=1e-24*Y.square().mean(0); ratio=torch.where(si<=tiny,torch.ones_like(si),(sc/si.clamp(min=1e-300)).clamp(max=1.)).min()
            w=torch.where(c,1.,ratio); q=w.sqrt()[:,None]; K=solve(D*q,Y*q)
        return K
    out["weighted"]=err(wls(I,comp))
    # complete rows, then refill missing by the fitted model's own step, refit twice
    K=fit(I,own); Z=I
    for _ in range(5):
        pred=torch.cat([Z[:1],torch.cat([Z[:-1],P@Z[:-1]],-1)@K.T]); Z=torch.where(m[...,None],X,pred); K=fit(Z,own)
    out["model refill x5"]=err(K)
    return out
for kind in("random_walk","laplacian","symmetric"):
  for nm,noise,forced in(("exact",0,0),("2% sensor noise",.02,0),("random forcing",0,.3)):
    for miss in(.03,.1,.3,.5):
        R=[run(kind,noise,forced,miss,s) for s in range(20)]
        ks=R[0].keys(); print(f"{kind:11s} {nm:16s} miss {miss:.0%}: "+"  ".join(f"{k} {st.median(r[k] for r in R):.3g}" for k in ks),flush=True)
