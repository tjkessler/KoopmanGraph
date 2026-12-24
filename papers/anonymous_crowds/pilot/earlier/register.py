"""The test planned for the taxis, rehearsed. Truth: driving and standing taxis, dense center, balanced or not. Tracks of one half give a
PREDICTION for what the anonymous fits of the other half must return, also when the fitted rule is wrong. Then the other half is counted.
usage: register.py pattern(waves|hot) people sets seed [extra taxis in one zone]"""
import math, sys, warnings, numpy as np, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
kind,N,M,seed0=sys.argv[1],int(float(sys.argv[2])),int(sys.argv[3]),int(sys.argv[4]); extra=float(sys.argv[5]) if len(sys.argv)>5 else 0.; L,D,so,go,tau,C=10.,.5,.5,.5,1.,20; q=2*math.pi/L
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
Rk=torch.stack(Rk,-1); tr=E.diagonal(dim1=-2,dim2=-1).sum(-1); det=torch.linalg.det(E); o=torch.ones_like(tr)
toep=lambda n:Rk[...,(torch.arange(n)[:,None]-torch.arange(n)).abs()]
c3=torch.stack([Rk[...,2]-Rk[...,1],1-Rk[...,2],Rk[...,1]-1],-1); c3=c3/c3[...,2:]          # kills a static pattern and a departure with balanced states
c4=torch.stack([-det,tr+det,-(1+tr),o],-1)                                                # (z - 1) det(z - E): kills a static pattern and any departure
def prepare(c):
    T=toep(c.shape[-1]); v=torch.einsum("uki,ukij,ukj->uk",c,T,c); dc=torch.stack([torch.gradient(c[...,j],spacing=(u,),dim=0)[0] for j in range(c.shape[-1])],-1)
    b=torch.einsum("uki,ukij,ukj->uk",c,T,dc)/v; return c,v,torch.cat([torch.zeros(1,K),torch.cumulative_trapezoid(b,u,dim=0)])
F={"three":prepare(c3),"four":prepare(c4)}
def score(a,name): c,v,adj=F[name]; return (-.5*v.log()-.5*(torch.einsum("ukj,jk->uk",c,a[:c.shape[-1]]))**2/v+adj).sum(1)

# rule 1 (wrong): one state, spreads with diffusivity d.  rule 2 (right): drive/stand with one unknown pace.
ex=torch.exp(-u[:,None]*D*r*tau); one3=torch.stack([ex,-(1+ex),torch.ones_like(ex)],-1); v1=2*(1-ex**2)
dex=torch.gradient(ex,spacing=(u,),dim=0)[0]; F["one"]=(one3,v1,ex/2)                                # half the trace, mode by mode
Pn=P.numpy()/P.numpy().sum(1,keepdims=True); cum=np.cumsum(Pn,1); X=grid.evaluate(lambda s:s["x"]).flatten()[f2]; Y=grid.evaluate(lambda s:s["y"]).flatten()[f2]; drv=grid.evaluate(go_).flatten()[f2]
zone=torch.exp(-((X-2.5)**2+(Y-2.5)**2)/2)*drv*w; wn=(w+extra*zone/zone.sum()).numpy(); wn=wn/wn.sum()
def tracks(n,rng):
    x=[rng.choice(2*S,n,p=wn)]
    for _ in range(3): x.append(np.minimum((cum[x[-1]]<rng.random((n,1))).sum(1),2*S-1))
    return [torch.tensor(a//2) for a in x]
rng=np.random.default_rng(seed0); T=[tracks(20000,rng) for _ in range(5)]
G=sum(torch.stack([V[t[i]] for i in range(4)],0)[:,None]*torch.stack([V[t[i]] for i in range(4)],0)[None] for t in T).sum(2)/100000   # 4 x 4 x modes
m1=torch.stack([sum(V[t[i]].sum(0) for t in T)/100000 for i in range(4)]); mm=m1[:,None]*m1[None]; G=G+(N-1)*(mm-G/100000)/(1-1/100000)   # second moment of COUNTS of N taxis
def expected(name): c,v,adj=F[name]; h=c.shape[-1]; return (-.5*v.log()-.5*torch.einsum("uki,ijk,ukj->uk",c,G[:h,:h],c)/v+adj).sum(1)
def counted(name,sets): return sum(score(a,name) for a in sets)
sets=[]
for m in range(M):
    n=[rng.multinomial(N,wn)]
    for _ in range(3): n.append(rng.multinomial(n[-1],Pn).sum(0))
    sets.append(torch.stack([V.T@torch.tensor(k.reshape(S,2).sum(1),dtype=torch.float64)/math.sqrt(N) for k in n]))
x0,x1=torch.cat([t[0] for t in T]),torch.cat([t[1] for t in T]); tr_=[]
for d in u[::4]: Pd=(1+(V*torch.exp(-d*D*r*tau))@V.T).clamp_min(1e-9)/S; tr_.append(Pd[x0,x1].log().sum())
print(f"{kind} extra {extra:.0%} seed {seed0}: one-state rule, diffusivity: tracks say {D*u[::4][torch.stack(tr_).argmax()]:.3f}, PREDICTED for three counts {D*u[expected('one').argmax()]:.3f}, FOUND {D*u[counted('one',sets).argmax()]:.3f}"
      f" | two-state rule, pace (true 1): PREDICTED for four counts {u[expected('four').argmax()]:.2f}, FOUND {u[counted('four',sets).argmax()]:.2f}")
