# ruff: noqa
"""Does a pairwise dictionary fix coupled oscillators on unseen networks?
Same data generator, seeds and score as benchmarks/network_transfer/run.py."""
import sys, statistics, itertools, warnings, importlib.util, math
import torch
warnings.filterwarnings("ignore")
R=str(__import__("pathlib").Path(__file__).resolve().parents[4])
sys.path.insert(0,R+"/src")
spec=importlib.util.spec_from_file_location("bench",R+"/benchmarks/network_transfer/run.py"); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import MultiTrajectory, GraphSnapshotSequence
from torch_geometric.data import Data
torch.set_num_threads(4)

def mono(x,deg):
    out=[torch.ones_like(x[...,:1])]
    for d in range(1,deg+1):
        for c in itertools.combinations_with_replacement(range(x.shape[-1]),d):
            out.append(torch.stack([x[...,i] for i in c]).prod(0,keepdim=False)[...,None])
    return torch.cat(out,-1)

def mean_nbr(x,ei):
    n=x.shape[-2]; deg=torch.bincount(ei[1],minlength=n).double().clamp(min=1)
    s=torch.zeros_like(x).index_add_(-2,ei[1],x[...,ei[0],:]); return s/deg[:,None]

class Pair:
    """x_i(t+1)-x_i(t) = W [phi(x_i), chi(x_i) (x) mean_j x_j]; re-evaluated each step (not a linear operator)."""
    def __init__(s,self_deg,pair_deg,ridge=1e-8): s.sd,s.pd,s.r=self_deg,pair_deg,ridge
    def feats(s,x,ei):
        f=[mono(x,s.sd)]
        m=mean_nbr(x,ei)
        if s.pd is not None:
            c=mono(x,s.pd); f.append((c[...,:,None]*m[...,None,:]).flatten(-2))
        return torch.cat(f,-1)
    def fit(s,data):
        A,B=[],[]
        for q in data:
            X=torch.stack([q[t].x for t in range(q.num_timesteps)]).double()
            A.append(s.feats(X[:-1],q[0].edge_index).flatten(0,1)); B.append((X[1:]-X[:-1]).flatten(0,1))
        A,B=torch.cat(A),torch.cat(B); sc=A.norm(dim=0).clamp(min=1e-12); A=A/sc
        n=A.shape[1]; s.W=torch.linalg.lstsq(torch.cat([A,math.sqrt(s.r)*torch.eye(n,dtype=A.dtype)]),torch.cat([B,torch.zeros(n,B.shape[1],dtype=B.dtype)]),driver="gelsd").solution/sc[:,None]
        return s
    def predict(s,g,steps):
        x=g.x.double(); out=[]
        for _ in range(steps):
            x=x+s.feats(x,g.edge_index)@s.W; out.append(Data(x=x.float(),edge_index=g.edge_index))
        return out

def cubic(x):  # node-wise dictionary up to degree 3, state first
    m=mono(x,3); return torch.cat([x,m[...,:1],m[...,1+x.shape[-1]:]],-1)

def noisy(q,s,g):
    return GraphSnapshotSequence([Data(x=q[t].x+s*torch.randn(q[t].x.shape,generator=g)*torch.tensor([1.,1.,0.]),edge_index=q[t].edge_index) for t in range(q.num_timesteps)])

M={"GraphDMD linear":lambda d:GraphDMDBaseline(adjacency="random_walk").fit(d),
"GraphDMD quadratic (published form)":lambda d:GraphDMDBaseline(dictionary="quadratic").fit(d),
"GraphDMD cubic":lambda d:GraphDMDBaseline(dictionary=cubic,adjacency="random_walk",ridge=1e-6).fit(d),
"re-lifted, self quad, nbr linear":lambda d:Pair(2,0).fit(d),
"re-lifted, self cubic, nbr linear":lambda d:Pair(3,0).fit(d),
"pairwise x_i*x_j":lambda d:Pair(2,1).fit(d),
"pairwise x_i*x_i*x_j":lambda d:Pair(3,2).fit(d)}
test=[b.simulate_kuramoto(60,21,10_000+g) for g in range(5)]
for noise in (0.,0.01,0.05):
    print("noise",noise)
    for name,f in M.items():
        e=[]
        for seed in range(5):
            g=torch.Generator().manual_seed(seed)
            d=[b.simulate_kuramoto(15,12,100*seed+k) for k in range(8)]
            if noise: d=[noisy(q,noise,g) for q in d]
            m=f(MultiTrajectory(d)); s=[b.forecast_error(m,q) for q in test]; e.append(sum(s)/5)
        print(f"  {name:38s} median {statistics.median(e):.3g}  ({min(e):.2g}-{max(e):.2g})",flush=True)
