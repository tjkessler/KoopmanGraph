# ruff: noqa
"""Independent check of the default coupling on tutorial 57's grid and on a graph with hubs."""
import json,sys,numpy as np,torch,warnings,statistics as st
warnings.filterwarnings("ignore"); R=str(__import__("pathlib").Path(__file__).resolve().parents[4]); sys.path.insert(0,R+"/src")
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
nb=json.load(open(R+"/examples/57_grid_waves_unseen_network.ipynb")); c=[''.join(x['source']) for x in nb['cells'] if x['cell_type']=='code']
exec(c[1]); exec(c[2][:c[2].index("train = Multi")])
def err(m,s,n=30):
    T=torch.stack([q.x for q in s][1:n+1]); F=torch.stack([g.x for g in m.predict(s[0],n)]); return float(((F-T)**2).sum()/(T**2).sum())
O=[(a,h,d) for a in("symmetric","random_walk","laplacian") for h in(1,2,3) for d in(1,2,4)]
rows=[]
for rep in range(6):
    tr=MultiTrajectory([recording(6,100*rep+s) for s in range(8)]); va=[recording(6,100*rep+50+s) for s in range(2)]; te=recording(12,100*rep+70)
    f={o:GraphDMDBaseline(time_step=DT,adjacency=o[0],filter_degree=o[1],delays=o[2],ridge=1e-8 if o[2]==1 else 1e-4).fit(tr) for o in O}
    b=min(O,key=lambda o:sum(err(f[o],v) for v in va)); rows.append((err(GraphDMDBaseline(time_step=DT).fit(tr),te),err(f[b],te),b))
print("default median %.3f  chosen on held-out graphs %.4f"%(st.median(r[0] for r in rows),st.median(r[1] for r in rows)),[r[2] for r in rows])
