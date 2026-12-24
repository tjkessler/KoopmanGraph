"""What is learned about the pace against how many people are recognized. Two snapshots of a square hall (side 7, D=0.25).
links = expected number of correct links of an observer who draws a matching from the posterior (dense crowd);
best  = the same for the best guess per person. Both do not depend on the number of people."""
import torch, math
from design import *
n,L,D=14,7.0,0.25; g=DensityGrid([DensityAxis("x",n,0,L),DensityAxis("y",n,0,L)]); T=[Diffusion("x","D"),Diffusion("y","D")]; c={"D":D}
I=torch.eye(n*n); u=torch.full((n*n,),1/(n*n)); X=g.evaluate(lambda s:s["x"]).flatten()
def rooms(k): e=torch.zeros(n,n//k); e[torch.arange(n),torch.arange(n)//k]=1; return torch.kron(e,e)
def links(P,p,O):
    J=O.T@(p[:,None]*P)@O; a=J.sum(1); b=J.sum(0); ok=b>0; post=J[:,ok]/b[ok]        # who of the first cell, given the second
    return (J[:,ok]**2/(a[:,None]*b[ok]).clamp_min(1e-300)).sum().item(), (J/a[:,None].clamp_min(1e-300)/b.clamp_min(1e-300)).max(1).values@a
def row(name,tau,p,O):
    F,K=info(T,c,[g],tau,p,O,["D"]); P=operators(T,c,[g],tau)[0]; q,b=links(P,p,O); f=F[0,0].item(); k=K[0,0].item()
    steady=abs(f)<1e-9
    print(f"{name:34s} links {q:6.1f}  best {b:6.1f}  " + (f"info {k:7.2f} for any crowd; bound (links-1)/2 = {(q-1)/2:6.2f}" if steady else "info (flow only) "+", ".join(f"{f*N:.1f} for {N}" for N in (100,1000,10000))))
for tau in (4,2,1,.5,.25): row(f"steady, lag {tau}",tau,u,I)
for k in (7,2): row(f"steady, lag 1, rooms of {k*L/n:g}",1,u,rooms(k))
for q in (.5,.75): 
    p=(X<L*q)*1.; p/=p.sum()
    for tau in (1,4): row(f"right {1-q:.0%} was empty, lag {tau}",tau,p,I)
    row(f"right {1-q:.0%} was empty, lag 4, rooms 3.5",4,p,rooms(7))
