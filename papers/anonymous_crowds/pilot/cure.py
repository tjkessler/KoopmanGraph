"""More people, more wrong - and the cure. Steady crowd in a hall with a wall and a door, log density +-0.3 (two waves per side).
All fits assume a FLAT steady density, which is wrong. Modes come from the library's operator for this map.
usage: cure.py people repeats [pattern strength] [cells per side]
library = DensityModel.fit; full = Gaussian likelihood of mode amplitudes; change = same, but only of their change."""
import math, sys, warnings, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
L,D,tau=10.0,0.25,1.0; n,R=int(sys.argv[1]),int(sys.argv[2]); A=float(sys.argv[3]) if len(sys.argv)>3 else 0.3; C=int(sys.argv[4]) if len(sys.argv)>4 else 20; m=40; q=2*math.pi/L
wall=lambda x,y:(x>=5)&(x<5.5)&~((y>=4)&(y<6))
grid=DensityGrid([DensityAxis("x",C,0,L),DensityAxis("y",C,0,L)],blocked=lambda s:wall(s["x"],s["y"]))
free=~grid.evaluate(lambda s:1.0*wall(s["x"],s["y"])).flatten().bool()
Q=DensityModel([Diffusion("x",1.0),Diffusion("y",1.0)]).rate_matrix(grid); Q=(Q.to_dense() if Q.layout!=torch.strided else Q)[free][:,free]
r,V=torch.linalg.eigh(-(Q+Q.T)/2); r=r[1:]; V=V[:,1:]*math.sqrt(int(free.sum()))         # modes of the flat model on this map
g=torch.exp(torch.linspace(math.log(.02),math.log(2),1500)); lam=torch.exp(-g[:,None]*r*tau)
def refl(z): z=z%(2*L); return torch.where(z>L,2*L-z,z)
def sim(seed):
    G=torch.Generator().manual_seed(seed); out=[]
    while sum(map(len,out))<n:
        z=L*torch.rand(2*n+50,2,generator=G); k=(torch.rand(len(z),generator=G)<torch.exp(A*(torch.cos(q*z)-1).sum(1)))&~wall(*z.T); out.append(z[k])
    a=torch.cat(out)[:n]; z=a
    for _ in range(m):
        new=refl(z-D*A*q*torch.sin(q*z)*tau/m+math.sqrt(2*D*tau/m)*torch.randn(n,2,generator=G)); z=torch.where(wall(*new.T)[:,None],z,new)
    p=torch.stack([a,z]); return grid.count({"x":p[...,0],"y":p[...,1]})
res={k:[] for k in("library","full","change")}; se=[]
for s in range(R):
    c=sim(s); f=DensityModel([Diffusion("x","D"),Diffusion("y","D")]).fit(DensityRecording(c,[0.,tau],grid),initial={"D":D}).report
    res["library"].append(f.coefficients["D"]); se.append(f.standard_errors["D"]); a,b=(V.T@c[i].flatten()[free]/math.sqrt(n) for i in(0,1))
    res["full"].append(g[(-.5*torch.log(1-lam**2)-.5*(a**2+b**2-2*lam*a*b)/(1-lam**2)).sum(1).argmax()].item())
    res["change"].append(g[(-.5*torch.log(1-lam)-.25*(b-a)**2/(1-lam)).sum(1).argmax()].item())
for k,v in res.items(): v=torch.tensor(v); print("    ",k,"exp(mean log) %.3f"%v.log().mean().exp(), "se of mean %.3f"%(v.std()/len(v)**.5))
x=D*r*tau; l=torch.exp(-x); full=(x**2*l**2*(1+l**2)/(1-l**2)**2).sum(); ch=.5*((x*l/(1-l))**2).sum()
print(f"{n:7d} "+"  ".join(f"{k} {torch.tensor(v).mean():.3f} +/- {torch.tensor(v).std():.3f}" for k,v in res.items())+f"  (library reports se {torch.tensor(se).median():.3f}; bounds full {D/full**.5:.3f}, change {D/ch**.5:.3f})")
