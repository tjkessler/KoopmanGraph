# ruff: noqa
"""Independent replication. Nodes do NOT influence each other; they share a smooth regional driver and are read with noise.
Does the documented check (fit with and without the graph, compare held-out error) say 'the graph matters'?"""
import sys, warnings, torch, statistics as st; warnings.filterwarnings("ignore")
R=str(__import__("pathlib").Path(__file__).resolve().parents[4]); sys.path.insert(0,R+"/src")
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
def make(seed,common,noise,couple=0.,T=400,N=60,mem=0.):
    g=torch.Generator().manual_seed(seed); pos=torch.rand(N,2,generator=g); D=torch.cdist(pos,pos); a=(D<.2).double(); a.fill_diagonal_(0)
    nn=D.topk(3,largest=False).indices[:,1:]; a[torch.arange(N)[:,None],nn]=1; a=((a+a.T)>0).double(); P=a/a.sum(1,keepdim=True)
    c=torch.rand(6,2,generator=g); L=torch.exp(-torch.cdist(pos,c)**2/.08); L=L/L.norm(dim=1,keepdim=True)
    x=torch.zeros(N); X=[]; f=torch.zeros(6)
    for t in range(T+50):
        f=mem*f+(1-mem**2)**.5*torch.randn(6,generator=g); w=common**.5*(L@f)+(1-common)**.5*torch.randn(N,generator=g)
        x=.9*x+couple*(P@x-x)+w
        if t>=50: X.append(x)
    X=torch.stack(X); return X+noise*X.std()*torch.randn(X.shape,generator=g), a.nonzero().T, P
def onestep(m,X,P,h):
    k=m.operator; z=m._lift(X[...,None]); 
    p=z@k.K_self.T+((P@z)@k.K_nbr.T if h else 0); return ((p[:-1,:,0]-X[1:])**2).mean().item()
common=.8
for mem in (0.,.5,.9):
  for noise in (0.,.1):
    yes=0; gain=[]; iv=0; ols=0
    for s in range(100):
        X,e,P=make(s,common,noise,mem=mem); A,B=X[:300],X[300:]
        q=GraphSnapshotSequence.from_arrays(A[...,None],e)
        m0,m1=(GraphDMDBaseline(filter_degree=h,adjacency="random_walk").fit(q) for h in (0,1))
        e0,e1=onestep(m0,B,P,0),onestep(m1,B,P,1); yes+=e1<e0; gain.append(100*(1-e1/e0))
        # test K_nbr=0: OLS iid rows vs instruments (readings at t-1) with scores summed over nodes per time step
        Xc=A-A.mean(0); D=torch.stack([Xc,Xc@P.T],-1); d,y,w=D[1:-1],Xc[2:],D[:-2]
        for iv_ in (False,True):
            z=w if iv_ else d; M=torch.linalg.inv(torch.einsum("tni,tnj->ij",z,d)); b=M@torch.einsum("tni,tn->i",z,y); r=y-d@b
            if iv_: sc=torch.einsum("tni,tn->ti",z,r); mid=sc.T@sc+(sc[1:].T@sc[:-1]+sc[:-1].T@sc[1:])   # one-lag correction: noise makes scores MA(1)
            else: mid=torch.einsum("tni,tnj->ij",z,z)*r.var()
            V=M@mid@M.T; t=(b[1]/V[1,1].clamp(min=1e-30)**.5).abs().item()>1.96
            if iv_: iv+=t
            else: ols+=t
    print(f"driver memory {mem} noise {noise:.0%}: held-out check says 'graph helps' {yes}% (median gain {st.median(gain):+.2f}%); plain t-test {ols}%; instrumented+clustered {iv}%",flush=True)
