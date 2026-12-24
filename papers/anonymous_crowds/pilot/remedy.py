"""The remedy: pace, steady density, imbalance, and share of recounted people, all from three counts of one crowd.
Hall with a wall and a door, true diffusivity 0.25, hot spot of strength hot (density exp(hot)-fold), a share extra of the crowd starts next to it.
two      library's likelihood, flat steady density          three    contrast of three counts, flat steady density (predicted: maximum of its expectation)
joint    contrast; the smooth steady density that makes it likeliest is found together with the pace   joint+   same with a free share recounted. Printed: mean+-scatter [median]
usage: remedy.py hot=1.5 extra=0.1 lag=1 N=1e5 R=12 blind=0.5 (share seen in one quarter of the hall) miss=0.1 (missed everywhere) slow=0.5 (wrong rule)"""
import math, sys, warnings, numpy as np, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
o=dict(hot="1.5",extra="0",lag="1",N="1e5",R="12",blind="1",miss="0",slow="1"); o.update(a.split("=") for a in sys.argv[1:]); hot,extra,tau,blind,miss,slow=(float(o[k]) for k in("hot","extra","lag","blind","miss","slow")); N,R=int(float(o["N"])),int(o["R"])
L,D,C=10.,.25,20; wall=lambda s:(s["x"]>=5)&(s["x"]<5.5)&~((s["y"]>=4)&(s["y"]<6)); grid=DensityGrid([DensityAxis("x",C,0,L),DensityAxis("y",C,0,L)],blocked=wall)
free=~grid.evaluate(lambda s:1.0*wall(s)).flatten().bool(); X=grid.evaluate(lambda s:s["x"]).flatten()[free]; Y=grid.evaluate(lambda s:s["y"]).flatten()[free]; S=len(X)
def dense(m): Q=m.rate_matrix(grid); Q=(Q.to_dense() if Q.layout!=torch.strided else Q)[free][:,free]; return Q if Q.sum(1).abs().max()<1e-9 else Q.T
e=lambda s:hot*torch.exp(-((s["x"]-7.5)**2+(s["y"]-5)**2)/2)
f=lambda s:torch.where(s["x"]<5,slow,1.)          # slow < 1: a rule the fits do not know, people are slower left of the wall
Qt=dense(DensityModel([Diffusion("x",D,f,kind="mixing"),Diffusion("y",D,f,kind="mixing"),Drift("x",D,lambda s:-(s["x"]-7.5)*e(s)*f(s)),Drift("y",D,lambda s:-(s["y"]-5)*e(s)*f(s))]))
P=torch.matrix_exp(Qt*tau).clamp_min(0); P/=P.sum(1,keepdim=True); w=torch.full((S,),1/S)
for _ in range(80): w=w@torch.matrix_power(P,64)
Q0=dense(DensityModel([Diffusion("x",1.),Diffusion("y",1.)])); g=torch.exp(torch.linspace(math.log(.02),math.log(8),260)); sg=torch.linspace(0,1-1e-6,4000)
def modes(v):                                     # rates of the library (exponential fitting) for a crowd that gathers as v; one unknown pace
    l=v.log(); z=l[:,None]-l[None]; B=torch.where(z.abs()<1e-9,torch.ones_like(z),z/torch.expm1(z)); A=torch.where(Q0>0,Q0*B,0.); A-=torch.diag(A.sum(1)); q=v.sqrt()
    r,U=torch.linalg.eigh(-(q[:,None]*A/q[None]+(q[:,None]*A/q[None]).T)/2); return r[1:].clamp_min(0),U[:,1:]/q[:,None]
def var(al,s): f=1-al; return f*(s**2+(1+s)**2+1)+al*2*(1-s**2), f*(1+2*s)+al*(1-s**2), 2*(1-s**2)-(s**2+(1+s)**2+1)
TAB={}
def table(al):
    if al not in TAB: v,b,_=var(al,sg); TAB[al]=torch.cat([torch.zeros(1),torch.cumulative_trapezoid(b/v,sg)])
    return TAB[al]
def fit(a,r,al):                                  # corrected likelihood of the contrast for a given share recounted
    s=torch.exp(-g[:,None]*r*tau); c=a[2]-(1+s)*a[1]+s*a[0]; v=var(al,s)[0]; p=s*(len(sg)-1)/sg[-1]; i=p.long().clamp(max=len(sg)-2); t=p-i; T=table(al)
    ll=(-.5*v.log()-.5*c**2/v+T[i]*(1-t)+T[i+1]*t).sum(1); k=ll.argmax(); vk,_,va=var(al,s[k]); return g[k].item(),(.5*va/vk*(c[k]**2/vk-1)).sum().item(),ll[k].item()
def share(a,r):                                   # second equation: the size of the contrast sets the share; largest root
    last=None
    for al in (1.,.97,.94,.9,.85,.8,.75,.7,.6,.5):
        u,h,ll=fit(a,r,al)
        if h>=0: return u,al,ll
        last=(u,al,ll)
    return last
def joint(n,free_share):
    """Climb the likelihood over the steady density v (log of it: 60 smooth modes) and the pace. Direction: static part of the counts that
    the current solution implies; a step is taken only if the likelihood rises. Two starts: mean of the counts, flat."""
    M=n[0].sum(); n=[m/m.sum()*M for m in n]; B=V[:,:60]; flat=torch.full((S,),1/S); best=(-1e99,0)
    def at(l): v=(l-l.max()).exp().clamp_min(1e-4); v=v/v.sum(); r,U=modes(v); a=[U.T@m/math.sqrt(M) for m in n]; f=share(a,r) if free_share else (lambda q:(q[0],1.,q[2]))(fit(a,r,1.)); return f[2]-.5*v.log().sum().item(),f[0],r,U,a,v
    b=V.T@((n[0]+n[1]+n[2])/3/M-flat); k=b.abs()*math.sqrt(M)>3; mean=(1+V[:,k]@b[k]).clamp_min(.02).log()
    for l in (B@(B.T@mean)/S,0*flat):
        now=at(l)
        for it in range(25):
            ll,u,r,U,a,v=now; s=torch.exp(-u*r*tau); q=(1-s).clamp_min(1e-9); b=.5*(a[1]-s*a[0]+a[2]-s*a[1])/q; x=(U@torch.where(b.abs()>2*torch.sqrt(.5*(1+s)/q),b,0*b))/math.sqrt(M)
            x=B@(B.T@x.clamp(-.9,3))/S; tries=((at(l+t*x),t) for t in (1.,.5,.2,.07,.02)); got=next(((f,t) for f,t in tries if f[0]>ll+.5),None)
            if got is None: break
            now=got[0]; l=l+got[1]*x
        best=max(best,(now[0],now[1]))
    return best[1]
r0,V=modes(torch.full((S,),1/S)); zone=torch.exp(-((X-7.5)**2+(Y-3.5)**2)/2)*w; start=(1-extra)*w+extra*zone/zone.sum(); see=(1-miss)*torch.where((X<5)&(Y<5),blind,1.)
def predicted():                                  # maximum of the expected contrast likelihood, exact moments of the counts
    p=[start,start@P,start@P@P]; pr=[torch.eye(S),P,P@P]; m=[V.T@q for q in p]; G={(i,j):((V.T*p[i])@pr[j-i]*V.T).sum(1)+(N-1)*m[i]*m[j] for i in range(3) for j in range(i,3)}
    s=torch.exp(-g[:,None]*r0*tau); c=[s,-(1+s),torch.ones_like(s)]; q=sum((1 if i==j else 2)*c[i]*c[j]*G[i,j] for i in range(3) for j in range(i,3)); v=2*(1-s**2); return g[(-.5*v.log()-.5*q/v+s/2).sum(1).argmax()].item()/D
out={k:[] for k in("two","three","joint","joint+")}; Pn=P.numpy()/P.numpy().sum(1,keepdims=True); p0=start.numpy()/start.numpy().sum(); plain=blind==1 and miss==0
for seed in range(R):
    rng=np.random.default_rng(seed); n=[rng.multinomial(N,p0)]
    for _ in range(2): n.append(rng.multinomial(n[-1],Pn).sum(0))
    n=[torch.tensor(m if plain else rng.binomial(m,see.numpy()),dtype=torch.float64) for m in n]; a=[V.T@m/math.sqrt(m.sum()) for m in n]; s=torch.exp(-g[:,None]*r0*tau)
    pr=(1+((s*(V.T@(n[0]/n[0].sum())))@V.T)).clamp_min(1e-9); out["two"].append(g[(pr.log()@n[1]).argmax()].item()/D); out["three"].append(fit(a,r0,1.)[0]/D)
    out["joint"].append(joint(n,False)/D); out["joint+"].append(joint(n,True)/D)
print(f"density {(w.max()/w.min()).item():4.0f}-fold extra {extra:.0%} lag {tau:g} blind {blind:g} miss {miss:g} slow {slow:g} N={N:.0e} | fitted/true  "+"  ".join(f"{k} {np.mean(v):.2f}+-{np.std(v):.2f} [{np.median(v):.2f}]"+(f" (predicted {predicted():.2f})" if k=="three" and plain else "") for k,v in out.items()),flush=True)
