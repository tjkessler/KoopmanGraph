# ruff: noqa
import torch, warnings; warnings.filterwarnings("ignore")
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence
import inspect
torch.manual_seed(0); N=30
a=(torch.rand(N,N)<.12).double(); a=((a+a.T)>0).double(); a.fill_diagonal_(0); r=torch.arange(N); a[r,(r+1)%N]=1; a[(r+1)%N,r]=1
e=a.nonzero().T; P=a/a.sum(1,keepdim=True); Ks=torch.tensor([[.7,-.4],[.4,.7]]).double(); Kn=torch.tensor([[.2,0.],[.1,.2]]).double()
x=torch.randn(N,2).double(); X=[x]
for _ in range(39): x=x@Ks.T+P@x@Kn.T; X.append(x)
X=torch.stack(X); m=torch.rand(40,N)>.2
print([p for p in inspect.signature(GraphSnapshotSequence.from_arrays).parameters])
for nm,fill in (("complete",X),("missing, filler 0",torch.where(m[...,None],X,torch.zeros_like(X))),("missing, filler 5",torch.where(m[...,None],X,torch.full_like(X,5.)))):
    kw={} if nm=="complete" else {"observation_mask":m}
    try: s=GraphSnapshotSequence.from_arrays(fill,e,**kw)
    except TypeError: s=GraphSnapshotSequence.from_arrays(fill,e,**({} if nm=="complete" else {"observation_masks":m}))
    g=GraphDMDBaseline(dictionary="linear",adjacency="random_walk").fit(s)
    print(f"{nm:20s} K_self error {(g.operator.K_self-Ks).norm()/Ks.norm():.2e}  K_nbr error {(g.operator.K_nbr-Kn).norm()/Kn.norm():.2e}")
