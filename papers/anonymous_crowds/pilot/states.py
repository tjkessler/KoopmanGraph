"""Hidden states and the number of counts. Taxis drive (diffusivity 0.5) or stand; nobody sees which. Unknown: one pace u (true 1).
Every fit uses the right rule but assumes a flat steady density; in truth there is a pattern. two, three: hidden states assumed in balance place by place.
four: contrast (z - 1) det(z - E), crowd by crowd. pooled: three counts, the static pattern removed by the mean over the M crowds, then det(z - E).
usage: states.py kind=waves|hot extra=0.1 N=1e5 R=estimates M=crowds_per_estimate mix=share_driving_at_first wait=intervals vary=1 (zone differs by crowd)"""
import math, sys, warnings, numpy as np, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
o=dict(kind="waves",extra="0",N="10000",R="8",M="5",mix="0.5",wait="0",vary="0"); o.update(a.split("=") for a in sys.argv[1:])
kind,extra,N,R,M,mix,wait,vary=o["kind"],float(o["extra"]),int(float(o["N"])),int(o["R"]),int(o["M"]),float(o["mix"]),int(o["wait"]),int(o["vary"]); L,D,so,go,tau,C=10.,.5,.5,.5,1.,20; q=2*math.pi/L
wall=lambda s:(s["x"]>=5)&(s["x"]<5.5)&~((s["y"]>=4)&(s["y"]<6)); ax=[DensityAxis("x",C,0,L),DensityAxis("y",C,0,L)]
grid=DensityGrid([*ax,DensityAxis.categories("status",["drive","stand"])],blocked=wall); flat=DensityGrid(ax,blocked=wall)
def dense(m,g,f): Q=m.rate_matrix(g); Q=(Q.to_dense() if Q.layout!=torch.strided else Q)[f][:,f]; return Q if Q.sum(1).abs().max()<1e-9 else Q.T
f2=~grid.evaluate(lambda s:1.0*wall(s)).flatten().bool(); f1=~flat.evaluate(lambda s:1.0*wall(s)).flatten().bool(); S=int(f1.sum())
if kind=="waves": dx=lambda s:-.3*q*torch.sin(q*s["x"]); dy=lambda s:-.3*q*torch.sin(q*s["y"])
else:             e=lambda s:1.5*torch.exp(-((s["x"]-7.5)**2+(s["y"]-5)**2)/2); dx=lambda s:-(s["x"]-7.5)*e(s); dy=lambda s:-(s["y"]-5)*e(s)
go_=lambda s:s.where(status="drive")
Qt=dense(DensityModel([Diffusion("x",D,go_),Diffusion("y",D,go_),Drift("x",D,lambda s:dx(s)*go_(s)),Drift("y",D,lambda s:dy(s)*go_(s)),Switch("status","drive","stand",so),Switch("status","stand","drive",go)]),grid,f2)
P=torch.matrix_exp(Qt*tau).clamp_min(0); P/=P.sum(1,keepdim=True); w=torch.full((2*S,),.5/S)
for _ in range(60): w=w@torch.matrix_power(P,64)
Q0=dense(DensityModel([Diffusion("x",1.),Diffusion("y",1.)]),flat,f1); r,V=torch.linalg.eigh(-(Q0+Q0.T)/2); r=r[1:]; V=V[:,1:]*math.sqrt(S)
u=torch.exp(torch.linspace(math.log(.08),math.log(8),240)); K=len(r)
A=torch.zeros(len(u),K,2,2); A[...,0,0]=-D*r-so; A[...,0,1]=so; A[...,1,0]=go; A[...,1,1]=-go; E=torch.matrix_exp(A*u[:,None,None,None]*tau)
pi=torch.tensor([go,so])/(go+so); one=torch.ones(2); Rk=[torch.ones(len(u),K)]; m=pi.expand(len(u),K,2)[...,None,:]
for _ in range(3): m=m@E; Rk.append((m@one)[...,0])
Rk=torch.stack(Rk,-1); tr=E.diagonal(dim1=-2,dim2=-1).sum(-1); det=torch.linalg.det(E); o_=torch.ones_like(tr)
toep=lambda n:Rk[...,(torch.arange(n)[:,None]-torch.arange(n)).abs()]
c3=torch.stack([Rk[...,2]-Rk[...,1],1-Rk[...,2],Rk[...,1]-1],-1); c3=c3/c3[...,2:]          # kills a static pattern and a departure with balanced states
c4=torch.stack([-det,tr+det,-(1+tr),o_],-1)                                                # (z - 1) det(z - E): kills a static pattern and any departure
def prepare(c):
    T=toep(c.shape[-1]); v=torch.einsum("uki,ukij,ukj->uk",c,T,c); dc=torch.stack([torch.gradient(c[...,j],spacing=(u,),dim=0)[0] for j in range(c.shape[-1])],-1)
    b=torch.einsum("uki,ukij,ukj->uk",c,T,dc)/v; return c,v,torch.cat([torch.zeros(1,K),torch.cumulative_trapezoid(b,u,dim=0)])
c2=torch.stack([det,-tr,o_],-1)                                                          # det(z - E): kills a departure; static pattern removed by the mean over crowds
F={"three":prepare(c3),"four":prepare(c4),"pooled":prepare(c2)}
def score(a,name): c,v,adj=F[name]; return (-.5*v.log()-.5*(torch.einsum("ukj,jk->uk",c,a[:c.shape[-1]]))**2/v+adj).sum(1)
X=grid.evaluate(lambda s:s["x"]).flatten()[f2]; Y=grid.evaluate(lambda s:s["y"]).flatten()[f2]; drv=grid.evaluate(go_).flatten()[f2]
def begin(rng):                                                  # steady pattern with a given share driving, plus extra taxis in one zone, all driving
    cx,cy=(rng.uniform(1,9),rng.uniform(1,9)) if vary else (2.5,2.5); zone=torch.exp(-((X-cx)**2+(Y-cy)**2)/2)*drv*w
    p=w*(drv*mix/.5+(1-drv)*(1-mix)/.5)+extra*zone/zone.sum(); return p.numpy()/p.numpy().sum()
Pn=P.numpy()/P.numpy().sum(1,keepdims=True); names=("two","three","four","pooled"); out={k:[] for k in names}; pair=lambda n:n.reshape(S,2).sum(1)
for est in range(R):
    ll={k:0. for k in names}; crowds=[]
    for st in range(M):
        rng=np.random.default_rng(1000*est+st); m=rng.multinomial(N,begin(rng))
        for _ in range(wait): m=rng.multinomial(m,Pn).sum(0)
        n=[m]
        for _ in range(3): n.append(rng.multinomial(n[-1],Pn).sum(0))
        a=torch.stack([V.T@torch.tensor(pair(m),dtype=torch.float64)/math.sqrt(N) for m in n]); crowds.append(a)
        ll["two"]=ll["two"]-.5*((a[1]-Rk[...,1]*a[0])**2).sum(1); ll["three"]=ll["three"]+score(a,"three"); ll["four"]=ll["four"]+score(a,"four")
    if M>1:
        c,v,adj=F["pooled"]; mean=sum(crowds)/M; q2=sum(torch.einsum("ukj,jk->uk",c,(a-mean)[:3])**2 for a in crowds); ll["pooled"]=((M-1)*(adj-.5*v.log())-.5*q2/v).sum(1)
    for k in names: out[k].append(u[ll[k].argmax()].item() if M>1 or k!="pooled" else float("nan"))
print(" ".join(f"{k}={v}" for k,v in o.items())+" | "+"  ".join(f"{k} {np.mean(v):.2f}+-{np.std(v):.2f}" for k,v in out.items()))
