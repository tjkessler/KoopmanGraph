# ruff: noqa
"""Tutorial 57's power grid. Linear graph step (library) vs rates with sum_j g(x_j-x_i), g cubic, fitted in integral form.
Modes: eigenvalues on the unseen 324-node grid vs exact small-swing values s=-g/2 +- sqrt(g^2/4-k*lam)."""
import json, sys, numpy as np, torch, statistics as st, warnings
warnings.filterwarnings("ignore"); R=str(__import__("pathlib").Path(__file__).resolve().parents[4]); sys.path.insert(0,R+"/src")
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
nb=json.load(open(R+"/examples/57_grid_waves_unseen_network.ipynb")); code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
exec(code[1]); src=code[2]; exec(src[:src.index("train = Multi")])
def lap(edges,n): L=np.zeros((n,n)); np.add.at(L,(edges[0],edges[1]),-1); L[range(n),range(n)]=-L.sum(1); return L
def feats(x,edges):            # x (T,N,2)
    d=x[:,edges[0]]-x[:,edges[1]]; n=x.shape[1]
    def agg(v): out=np.zeros((x.shape[0],n)); np.add.at(out.T,edges[1],v.T); return out
    th,om=x[...,0],x[...,1]
    return np.stack([th,om,th**3,om**3,agg(d[...,0]),agg(d[...,1]),agg(d[...,0]**3),agg(d[...,1]**3)],-1)
Q=np.array([7,32,12,32,7])*2/45*DT
def pairfit(seqs):
    A,B=[],[]
    for x,e in seqs:
        F=feats(x,e); T=len(x)
        for t in range(T-4): A.append(np.tensordot(Q,F[t:t+5],1)); B.append(x[t+4]-x[t])
    A,B=np.concatenate(A),np.concatenate(B); return np.linalg.lstsq(A,B,rcond=None)[0]
pos,ed=make_grid(18,7); L=lap(ed,324); lam=np.linalg.eigvalsh(L)[1:]
exact=-DAMPING/2+np.sqrt(np.complex128(DAMPING**2/4-COUPLING*lam))
truth=simulate(ed,disturbance(pos,center=(4,5)),steps=76)
def pairforecast(W,x0,steps,sub=10):
    f=lambda x:(feats(x[None],ed)[0]@W); x=x0.copy(); out=[]; h=DT/sub
    for _ in range(steps):
        for _ in range(sub):
            a=f(x);b=f(x+h/2*a);c=f(x+h/2*b);d=f(x+h*c); x=x+h/6*(a+2*b+2*c+d)
        out.append(x)
    return np.stack(out)
for noise in (0.,.01,.03):
    r={k:[] for k in("lin2 freq","lin2 damp","lin2 err","lin2 d4 freq","lin2 d4 damp","lin2 d4 err","pair freq","pair damp","pair err")}
    for rep in range(5):
        S_=[recording(6,1000*rep+s,noise=noise) for s in range(8)]
        x0=truth[0]+noise*np.random.default_rng(rep).standard_normal(truth[0].shape)
        for d,nm in ((1,"lin2"),(4,"lin2 d4")):
            m=GraphDMDBaseline(time_step=DT,adjacency="laplacian",filter_degree=2,dictionary="linear",delays=d,ridge=1e-8 if d==1 else 1e-4).fit(MultiTrajectory(S_))
            Ks=[m.operator._self.K]+[q.K for q in m.operator._coupling_factors()]; Ks=[k.detach().numpy() for k in Ks]
            s=[]
            for l,ex in zip(lam,exact):
                mu=np.log(np.linalg.eigvals(sum(k*l**i for i,k in enumerate(Ks))).astype(complex))/DT; s.append(mu[np.argmin(abs(mu-ex))])
            s=np.array(s); r[nm+" freq"].append(100*np.median(s.imag/exact.imag-1)); r[nm+" damp"].append(100*np.median(s.real/exact.real-1))
            if d==1:
                g=GraphSnapshotSequence.from_arrays(torch.tensor(np.stack([x0])),torch.tensor(ed.copy()))
                f=np.stack([q.x.numpy() for q in m.predict(g[0],75)]); r[nm+" err"].append(((f-truth[1:])**2).sum()/(truth[1:]**2).sum())
            else: r[nm+" err"].append(float("nan"))
        W=pairfit([(np.stack([q.x.numpy() for q in s]),s.edge_index.numpy()) for s in S_]).T    # (2,8)
        a=[]
        for l,ex in zip(lam,exact):
            mu=np.linalg.eigvals(W[:,:2]-l*W[:,4:6]); a.append(mu[np.argmin(abs(mu-ex))])
        a=np.array(a); r["pair freq"].append(100*np.median(a.imag/exact.imag-1)); r["pair damp"].append(100*np.median(a.real/exact.real-1))
        f=pairforecast(W.T,x0,75); r["pair err"].append(((f-truth[1:])**2).sum()/(truth[1:]**2).sum())
    print(f"noise {noise}: "+"; ".join(f"{k} {st.median(v):+.3g}" for k,v in r.items()),flush=True)
