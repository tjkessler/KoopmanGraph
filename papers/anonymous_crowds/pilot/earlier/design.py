"""Flow (per person) and flicker (per crowd) information from the Gaussian limit of anonymous counts."""
import math, warnings, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_default_dtype(torch.float64)
def operators(model_terms, coef, grids, tau):
    m = DensityModel(model_terms, coefficients=coef)
    out=[]
    for g in grids:
        Q = m.rate_matrix(g); Q = Q.to_dense() if Q.is_sparse or Q.layout!=torch.strided else Q
        if Q.sum(1).abs().max() > Q.sum(0).abs().max(): Q = Q.T   # rows sum to zero
        out.append(torch.matrix_exp(Q*tau))
    return out
def moments(Ps, p0, O):
    p=[p0]; 
    for P in Ps: p.append(p[-1]@P)
    k=len(p); n=O.shape[1]; mu=torch.cat([q@O for q in p]); C=torch.zeros(k*n,k*n)
    for a in range(k):
        T=torch.eye(len(p0))
        for b in range(a,k):
            if b>a: T=T@Ps[b-1]
            B=O.T@(p[a][:,None]*T)@O - torch.outer(p[a]@O,p[b]@O)
            C[a*n:(a+1)*n,b*n:(b+1)*n]=B; C[b*n:(b+1)*n,a*n:(a+1)*n]=B.T
    return mu,C
def info(terms, coef, grids, tau, p0, O, wrt):
    f=lambda c: moments(operators(terms,c,grids,tau),p0,O)
    mu,C=f(coef); w,V=torch.linalg.eigh(C); keep=w>1e-10*w.max(); A=V[:,keep]/w[keep].sqrt()
    dm,dC=[],[]
    for name in wrt:  # derivative with respect to log coefficient
        h=1e-3; up=dict(coef);dn=dict(coef);up[name]*=1+h;dn[name]*=1-h
        (m1,C1),(m2,C2)=f(up),f(dn); dm.append(A.T@((m1-m2)/(2*h))); dC.append(A.T@((C1-C2)/(2*h))@A)
    F=torch.tensor([[a@b for b in dm] for a in dm]); K=torch.tensor([[0.5*(a*b).sum() for b in dC] for a in dC])
    return F,K
if __name__=="__main__":
    n=14; L=7.0; D=0.25; tau=1.0
    ax=[DensityAxis("x",n,0,L),DensityAxis("y",n,0,L)]; T=[Diffusion("x","D"),Diffusion("y","D")]; c={"D":D}
    open_=DensityGrid(ax); wall=DensityGrid(ax,blocked=lambda s:(s["x"]>=3)&(s["x"]<3.5)&~((s["y"]>=3)&(s["y"]<4)))
    I=torch.eye(n*n); u=torch.full((n*n,),1/(n*n))
    print("M (Weyl) =",L*L/(4*D*tau)/6.018)
    def show(name,g,p,k=1):
        F,K=info(T,c,g,tau,p,I,["D"]); print(f"{name:58s} flow/person {F[0,0]:.4f}  flicker/crowd {K[0,0]:.2f}  crossover crowd {K[0,0]/max(F[0,0].item(),1e-12):.0f}")
    show("steady, 2 snapshots",[open_],u); show("steady, 4 snapshots",[open_]*3,u)
    free=1.0*(~(wall.blocked if hasattr(wall,'blocked') else torch.zeros(n,n,dtype=bool))).flatten().double()
    free=free/free.sum()
    show("steady, wall put up: uniform stays uniform",[wall],free)
    X=open_.evaluate(lambda s:s["x"]).flatten()
    for q in (0.5,0.75,0.9):
        p=(X<L*q)*1.0; p/=p.sum(); show(f"right {1-q:.0%} of the hall was empty, now opened",[open_],p)
