# ruff: noqa
"""Re-lift the library's own fitted GraphDMDBaseline every step: does it survive noise and longer horizons?"""
import re, statistics as st
src=open(str(__import__("pathlib").Path(__file__).parent) + "/pairwise.py").read(); exec(src[:src.index("M={")])
def relift(m,g,steps,k=1,clip=None):
    x=g.x.double(); out=[]; z=m._lift(x)
    for t in range(steps):
        z=m.operator(z,g.edge_index,None); x=z[:,:x.shape[1]]
        if clip is not None: x=torch.maximum(torch.minimum(x,clip[1]),clip[0])
        out.append(Data(x=x.float(),edge_index=g.edge_index))
        if not x.isfinite().all() or x.abs().max()>1e100: return out+[Data(x=torch.full_like(g.x,float('inf')),edge_index=g.edge_index)]*(steps-t-1)
        if (t+1)%k==0: z=m._lift(x)
    return out
class W:
    def __init__(s,m,**k): s.m,s.k=m,k
    def predict(s,g,n): return relift(s.m,g,n,**s.k)
for H in (21,61):
  test=[b.simulate_kuramoto(60,H,10_000+g) for g in range(5)]
  for noise in (0.,.01,.05):
    r={}
    for seed in range(8):
        g=torch.Generator().manual_seed(seed); d=[b.simulate_kuramoto(15,12,100*seed+k) for k in range(8)]
        if noise: d=[noisy(q,noise,g) for q in d]
        X=torch.cat([q[t].x for q in d for t in range(q.num_timesteps)]).double(); lo,hi=X.min(0).values,X.max(0).values; c=(lo-.1*(hi-lo),hi+.1*(hi-lo))
        for nm,dic in (("quadratic","quadratic"),("cubic",cubic)):
            m=GraphDMDBaseline(dictionary=dic,ridge=1e-6).fit(MultiTrajectory(d))
            P=Pair(3,2).fit(d)
            for v,mm in (("linear",m),("relift1",W(m,k=1)),("relift1+range limit",W(m,k=1,clip=c)),("relift5+range limit",W(m,k=5,clip=c)))+((("pairwise",P),) if nm=="cubic" else ()):
                e=[b.forecast_error(mm,q) for q in test]; r.setdefault(nm+" "+v,[]).append(sum(e)/5)
    print(f"steps {H-1} noise {noise}: "+"; ".join(f"{k} {st.median(v):.3g} (max {max(v):.2g})" for k,v in r.items()),flush=True)
