"""Design calculation for the taxi test. City 30 x 30 km, cells of 1.5 km, about 5 km of movement in half an hour (12.5 km^2/h).
Truth: taxis gather in the center. Model: taxis spread, center forgotten. Same fits as in ocean.py. usage: city.py lag_hours repeats"""
import math, sys, warnings, numpy as np, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
lag,R=float(sys.argv[1]),int(sys.argv[2]); LX,LY,D=30.,30.,12.5; U=0.
grid=DensityGrid([DensityAxis("x",20,0,LX),DensityAxis("y",20,0,LY)]); S=400
gx=lambda s:-U*torch.sin(math.pi*s["x"]/LX)*torch.cos(math.pi*s["y"]/LY); gy=lambda s:U*LY/LX*torch.cos(math.pi*s["x"]/LX)*torch.sin(math.pi*s["y"]/LY)
def Q(d,conv):
    e=lambda s:conv*d*torch.exp(-((s["x"]-15)**2+(s["y"]-15)**2)/2/6.**2)/6.**2
    m=DensityModel([Diffusion("x",d),Diffusion("y",d),Drift("x",1.,lambda s:gx(s)-(s["x"]-15)*e(s)),Drift("y",1.,lambda s:gy(s)-(s["y"]-15)*e(s))]).rate_matrix(grid)
    m=m.to_dense() if m.layout!=torch.strided else m; return m if m.sum(1).abs().max()<1e-9 else m.T
def steady(P):
    w=torch.full((S,),1/S)
    for _ in range(40): w=w@torch.matrix_power(P,64)
    return w/w.sum()
Pt=torch.matrix_exp(Q(D,2.0)*lag).clamp_min(0); Pt/=Pt.sum(1,keepdim=True); w=steady(Pt)
g=D*torch.exp(torch.linspace(math.log(.02),math.log(6),80)); Ps=[torch.matrix_exp(Q(d.item(),0.)*lag) for d in g]; v=steady(Ps[45]); Pn=(Pt/Pt.sum(1,keepdim=True)).numpy()
print(f"lag {lag} h: density of taxis varies {w.max()/w.min():.1f}-fold; steady density of the model {v.max()/v.min():.2f}-fold")
# trap curve from the full forecast (no linearization): misfit grows with N, fluctuations do not
flow=torch.stack([(w*(w@P).log()).sum() for P in Ps]); A=Pt.T@(w[:,None]*torch.eye(S)); flick=torch.stack([-.5*((w-2*((Pt.T*w)*P.T).sum(1)+((P.T**2)*w).sum(1))/(w@P)).sum() for P in Ps])
curve=lambda N:g[(N*flow+flick).argmax()].item()/D
inv=[]
for P in Ps:
    C=2*(torch.diag(v)-P.T@(v[:,None]*P)); K=C[:-1,:-1]; ch=torch.linalg.cholesky(K+1e-15*torch.eye(S-1)); inv.append((ch,-ch.diagonal().log().sum()+.5*P.trace()))
drift=w*(1+.13*torch.cos(math.pi*grid.evaluate(lambda s:s["x"]).flatten()/LX)); drift/=drift.sum()
for name,start in (("balanced",w),("13% imbalance",drift)):
  for N in (300,1000,3000,10000,30000,100000):
    two,thr=[],[]
    for seed in range(R):
        rng=np.random.default_rng(seed); n=[rng.multinomial(N,start.numpy()/start.numpy().sum())]
        for _ in range(2): n.append(rng.multinomial(n[-1],Pn).sum(0))
        n=[torch.tensor(m,dtype=torch.float64) for m in n]; two.append(g[torch.stack([(n[1]*(n[0]@P).clamp_min(1e-9).log()).sum() for P in Ps]).argmax()].item()/D)
        ll=[]
        for P,(ch,k) in zip(Ps,inv): c=((n[2]-n[1]@P)-(n[1]-n[0]@P))/math.sqrt(N); z=torch.linalg.solve_triangular(ch,c[:-1,None],upper=False); ll.append(k-.5*(z**2).sum())
        thr.append(g[torch.stack(ll).argmax()].item()/D)
    print(f"  {name:14s} N={N:6d} fitted/true diffusivity: two counts {np.mean(two):.2f}+-{np.std(two):.2f}"+(f" (predicted {curve(N):.2f})" if name=="balanced" else " "*17)+f"   three counts {np.mean(thr):.2f}+-{np.std(thr):.2f}",flush=True)
