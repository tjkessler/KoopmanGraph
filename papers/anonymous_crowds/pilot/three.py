"""Two counts or three? Hall with a wall and a door; every fit assumes a flat steady density. True D = 0.25, no grid blur.
usage: three.py pattern(waves|hot) imbalance missed people repeats
multinomial = the library's likelihood, two counts;  anchored = same, steady density estimated from the counts;
change = change of modes, two counts;  three = contrast (n2 - n1 P) - (n1 - n0 P), three counts;  three+ = same with unknown share missed"""
import math, sys, warnings, numpy as np, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
kind,imb,miss,N,R=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(float(sys.argv[4])),int(sys.argv[5]); L,D,tau,C=10.,.25,1.,20; q=2*math.pi/L
wall=lambda s:(s["x"]>=5)&(s["x"]<5.5)&~((s["y"]>=4)&(s["y"]<6)); grid=DensityGrid([DensityAxis("x",C,0,L),DensityAxis("y",C,0,L)],blocked=wall)
free=~grid.evaluate(lambda s:1.0*wall(s)).flatten().bool(); X=grid.evaluate(lambda s:s["x"]).flatten()[free]; Y=grid.evaluate(lambda s:s["y"]).flatten()[free]; S=len(X)
def dense(m): Q=m.rate_matrix(grid); Q=(Q.to_dense() if Q.layout!=torch.strided else Q)[free][:,free]; return Q if Q.sum(1).abs().max()<Q.sum(0).abs().max()+1e-12 else Q.T
if kind=="waves": dx=lambda s:-.3*q*torch.sin(q*s["x"]); dy=lambda s:-.3*q*torch.sin(q*s["y"])
else:             e=lambda s:1.5*torch.exp(-((s["x"]-7.5)**2+(s["y"]-5)**2)/2); dx=lambda s:-(s["x"]-7.5)*e(s); dy=lambda s:-(s["y"]-5)*e(s)
Qt=dense(DensityModel([Diffusion("x",D),Diffusion("y",D),Drift("x",D,dx),Drift("y",D,dy)])); P=torch.matrix_exp(Qt*tau).clamp_min(0); P/=P.sum(1,keepdim=True)
w=torch.full((S,),1/S)
for _ in range(60): w=w@torch.matrix_power(P,64)
Q0=dense(DensityModel([Diffusion("x",1.),Diffusion("y",1.)])); r,V=torch.linalg.eigh(-(Q0+Q0.T)/2); r=r[1:]; V=V[:,1:]*math.sqrt(S)
g=torch.exp(torch.linspace(math.log(.03),math.log(3),160)); s=torch.exp(-g[:,None]*r*tau)
def multinomial(n0,n1,r,U,w):   # U: modes, w: steady density of the model
    a=U.T@(n0/n0.sum()); e=torch.exp(-g[:,None]*r*tau); p=(w*(1+(e*a)@U.T)).clamp_min(1e-12); return g[(p.log()@n1).argmax()].item()
def anchored(n0,n1):
    a=V.T@(n0+n1)/(n0+n1).sum(); keep=a.abs()*(n0.sum()**.5)>3; v=(1+V[:,keep]@a[keep]).clamp_min(.05); v/=v.sum()
    h=torch.sqrt(v[None]/v[:,None]); A=torch.where(Q0>0,Q0*h,0); A-=torch.diag(A.sum(1)); M=torch.sqrt(v)[:,None]*A/torch.sqrt(v)[None]
    e,B=torch.linalg.eigh(-(M+M.T)/2); return multinomial(n0,n1,e[1:],B[:,1:]/torch.sqrt(v)[:,None],v)
sg=torch.linspace(0,.9999,2000)
def pieces(al,s):               # variance of the contrast and its unbiasing term, for a share al that is counted
    f=1-al; v=f*(s**2+(1+s)**2+1)+al*2*(1-s**2); b=f*(1+2*s)+al*(1-s**2); return v,b
def three(n,alphas):
    a0,a1,a2=(V.T@m/math.sqrt(N*(1-miss)) for m in n); c=a2-(1+s)*a1+s*a0; best=(-1e99,0)
    for al in alphas:
        v,b=pieces(al,sg); adj=torch.cat([torch.zeros(1),torch.cumulative_trapezoid(b/v,sg)]); i=(s/.9999*1999).long().clamp(max=1998); t=s/.9999*1999-i
        ll=(-.5*pieces(al,s)[0].log()-.5*c**2/pieces(al,s)[0]+adj[i]*(1-t)+adj[i+1]*t).sum(1); k=ll.argmax(); best=max(best,(ll[k].item(),g[k].item()))
    return best[1]
start=w*(1+imb*torch.cos(4*math.pi*Y/L)); start/=start.sum(); Pn=P.numpy()/P.numpy().sum(1,keepdims=True); names=("multinomial","anchored","change","three","three+"); out={k:[] for k in names}
for seed in range(R):
    rng=np.random.default_rng(seed); n=[rng.multinomial(N,start.numpy()/start.numpy().sum())]
    for _ in range(2): n.append(rng.multinomial(n[-1],Pn).sum(0))
    n=[torch.tensor(rng.binomial(m,1-miss) if miss else m,dtype=torch.float64) for m in n]
    a,b=(V.T@m/math.sqrt(N*(1-miss)) for m in n[:2]); out["multinomial"].append(multinomial(n[0],n[1],r,V,torch.full((S,),1/S))); out["anchored"].append(anchored(n[0],n[1]))
    out["change"].append(g[(-.5*torch.log(1-s)-.25*(b-a)**2/(1-s)).sum(1).argmax()].item()); out["three"].append(three(n,[1.])); out["three+"].append(three(n,[1.,.98,.95,.9,.85,.8,.7,.6]))
print(f"{kind:5s} imbalance {imb:.0%} missed {miss:.0%} N={N:8d} "+"  ".join(f"{k} {np.mean(v):.3f}+-{np.std(v):.3f}" for k,v in out.items()))
