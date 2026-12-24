# ruff: noqa
"""Choice of settings on held-out graphs, with and without a growth guard on the target graph, when the target has larger hubs than training."""
import json,sys,numpy as np,torch,warnings,statistics as st
warnings.filterwarnings("ignore"); R=str(__import__("pathlib").Path(__file__).resolve().parents[4]); sys.path.insert(0,R+"/src")
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
nb=json.load(open(R+"/examples/57_grid_waves_unseen_network.ipynb")); c=[''.join(x['source']) for x in nb['cells'] if x['cell_type']=='code']
exec(c[1]); exec(c[2][:c[2].index("train = Multi")])
def scalefree(n,m,rng):
    e=[(i,j) for i in range(m+1) for j in range(i)]; d=np.zeros(n)
    for i,j in e: d[i]+=1; d[j]+=1
    for v in range(m+1,n):
        for u in rng.choice(v,m,replace=False,p=d[:v]/d[:v].sum()): e.append((v,u)); d[v]+=1; d[u]+=1
    e=np.array(e); return np.concatenate([e,e[:,::-1]]).T,int(d.max())
def rec(n,seed,amp=.3):
    rng=np.random.default_rng(seed); E,dm=scalefree(n,2,rng); x=simulate(E,amp*rng.standard_normal((n,2))*[.35,1.],40); x=x+NOISE*rng.standard_normal(x.shape)
    return GraphSnapshotSequence.from_arrays(torch.tensor(x),torch.tensor(E.copy())),dm
def err(m,s,n=30):
    T=torch.stack([q.x for q in s][1:n+1]); F=torch.stack([g.x for g in m.predict(s[0],n)]); e=float(((F-T)**2).sum()/(T**2).sum()); return e if np.isfinite(e) else 1e99
def rho(m,s): return float(m.spectrum(s.edge_index,s.num_nodes).eigenvalues.abs().max())
O=[(a,h,d) for a in("symmetric","random_walk","laplacian") for h in(1,2,3) for d in(1,2,4)]
rows=[]; hit=[0,0,0,0]
for rep in range(12):
    tr=[rec(40,1000*rep+s)[0] for s in range(8)]; va=[rec(40,1000*rep+50+s)[0] for s in range(2)]; te,dm=rec(300,1000*rep+70); hold=float(((torch.stack([q.x for q in te][1:31])-te[0].x)**2).sum()/(torch.stack([q.x for q in te][1:31])**2).sum())
    f={o:GraphDMDBaseline(time_step=DT,adjacency=o[0],filter_degree=o[1],delays=o[2],ridge=1e-8 if o[2]==1 else 1e-4).fit(MultiTrajectory(tr)) for o in O}
    v={o:sum(err(f[o],q) for q in va)/2 for o in O}; order=sorted(O,key=v.get)
    ok={o:rho(f[o],te)**30<=10*max(1.,max(rho(f[o],q) for q in va)**30) for o in O}
    for o in O: bad=err(f[o],te)>hold; hit[0]+=bad and not ok[o]; hit[1]+=bad; hit[2]+=(not bad) and not ok[o]; hit[3]+=not bad
    g=next(o for o in order if ok[o]); rows.append((err(GraphDMDBaseline(time_step=DT).fit(MultiTrajectory(tr)),te),err(f[order[0]],te),err(f[g],te),min(err(f[o],te) for o in O),hold,dm,order[0],g))
for i,n in enumerate(("default","chosen","chosen + guard","best possible","hold last")): x=[r[i] for r in rows]; print(f"{n:15s} median {st.median(x):.3g}  worst {max(x):.2g}  worse than hold-last {sum(r[i]>r[4] for r in rows)}/12")
print("largest hub",[r[5] for r in rows]); print("chosen",[r[6] for r in rows]); print("guarded",[r[7] for r in rows]); print(f"guard: finds {hit[0]}/{hit[1]} failures, flags {hit[2]}/{hit[3]} good forecasts")
