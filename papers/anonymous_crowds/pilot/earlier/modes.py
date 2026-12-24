"""Each Koopman mode of a steady crowd is one noisy number. Estimate D from mode correlations; compare with the bound
and with composite likelihood (library: 0.085-0.10 scatter at D=0.25 in this hall)."""
import numpy as np
rng=np.random.default_rng(0); L=10.;D=.25;tau=1.;Kmax=14
k=np.array([(a,b) for a in range(Kmax) for b in range(Kmax) if a+b>0]); r=(np.pi/L)**2*(k**2).sum(1)
norm=np.where(k==0,1,np.sqrt(2)).prod(1)
def amp(z): 
    cx=np.cos(np.pi/L*np.outer(np.arange(Kmax),z[:,0])); cy=np.cos(np.pi/L*np.outer(np.arange(Kmax),z[:,1])); return (cx@cy.T)[k[:,0],k[:,1]]*norm/np.sqrt(len(z))
def refl(z): z=z%(2*L); return np.where(z>L,2*L-z,z)
grid=np.exp(np.linspace(np.log(.02),np.log(2),2000)); lam=np.exp(-np.outer(grid,r)*tau)
def fit(paths):
    ll=0
    for a,b in zip(paths[:-1],paths[1:]): ll=ll-0.5*np.log(1-lam**2).sum(1)-0.5*((a**2+b**2)[None]-2*lam*(a*b)[None]+0*lam).__truediv__(1-lam**2).sum(1)+0.5*(b**2).sum()*0
    return grid[np.argmax(ll)]
x=D*r*tau; l2=np.exp(-2*x); M=(x*x*l2*(1+l2)/(1-l2)**2).sum()
print(f"modes' worth M = {M:.1f} tracked people (area formula {L*L/(4*D*tau)/6.018:.1f}); bound on scatter {D/np.sqrt(M):.4f}")
for n in (10,30,100,1000,10000,100000):
    e=[]
    for s in range(400 if n<=10000 else 100):
        z=L*rng.random((n,2)); w=refl(z+np.sqrt(2*D*tau)*rng.standard_normal((n,2))); e.append(fit([amp(z),amp(w)]))
    e=np.array(e); print(f"{n:7d} people: mean {e.mean():.4f}  scatter {e.std():.4f}  sd of log {np.log(e).std():.3f}  tracked {D/np.sqrt(n):.4f}")
