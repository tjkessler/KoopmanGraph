"""Known node constants and inputs that multiply the state, against what the library offers today. Simulated."""
import warnings; warnings.simplefilter('ignore')
import numpy as np, torch
from scipy.integrate import solve_ivp
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.graph_utils import scale_by_node
torch.set_num_threads(1)
def graph(n,rng):
    # random tree plus extra links
    e={(int(rng.integers(0,i)),i) for i in range(1,n)}
    while len(e)<int(1.5*n):
        a,b=sorted(rng.integers(0,n,2).tolist()); 
        if a!=b: e.add((a,b))
    A=np.zeros((n,n)); 
    for a,b in e: A[a,b]=A[b,a]=1
    return A
def edges(A): i,j=np.nonzero(A); return torch.tensor(np.stack([i,j]))
def rel(F,X): return float(((F-X)**2).sum()/((X-X.mean(0,keepdims=True)*0-0)**2).sum())
# ---------- (a) swing equation, inertia and damping known per node
def swing(A,m,d,rng,T=60,dt=0.2,amp=0.3,noise=0.003):
    n=len(A)
    def f(t,y): th,w=y[:n],y[n:]; return np.r_[w,(-d*w-(A*np.sin(th[:,None]-th[None])).sum(1))/m]
    s=solve_ivp(f,(0,T*dt),np.r_[rng.normal(0,amp,n),rng.normal(0,amp,n)],t_eval=np.arange(T)*dt,rtol=1e-8,atol=1e-9)
    X=np.stack([s.y[:n].T,s.y[n:].T],-1); return X, X+noise*rng.normal(size=X.shape)
def fit_mod(data,basis,hops=2):
    """x+ = sum_k basis_k(i) * (self + laplacian hops) x"""
    P,Q=[],[]
    for A,mods,Y in data:
        P.append(design(Y[:-1],A,mods,basis,hops)); Q.append(Y[1:].reshape(-1,Y.shape[-1]))
    P,Q=np.concatenate(P),np.concatenate(Q); sc=np.sqrt((P**2).mean(0))+1e-300; G=(P/sc)
    return np.linalg.solve(G.T@G+1e-8*len(G)*np.eye(G.shape[1]),G.T@Q)/sc[:,None]
def design(Y,A,mods,basis,hops):
    Lp=np.diag(A.sum(1))-A; H=[Y]
    B=np.stack([b(mods) for b in basis],-1)  # n,k
    # products of filters and node constants: hop k applies L then the constants, so one hop at a time
    out=[Y[...,None]*B[None,:,None,:]]; cur=Y
    for _ in range(hops):
        cur=np.einsum('ij,tjf->tif',Lp,cur); out.append(cur[...,None]*B[None,:,None,:])
    return np.concatenate([o.reshape(len(Y)*len(A),-1) for o in out],1)
def roll(K,x0,A,mods,basis,hops,steps):
    out=[x0]
    for _ in range(steps): out.append((design(out[-1][None],A,mods,basis,hops)@K).reshape(x0.shape))
    return np.stack(out)
def pilot_a(seed,spread):
    rng=np.random.default_rng(seed); tr=[]
    draw=lambda n:(np.exp(rng.uniform(-spread,spread,n)),0.3*np.exp(rng.uniform(-spread,spread,n)))
    for _ in range(8):
        A=graph(30,rng); m,d=draw(30); X,Y=swing(A,m,d,rng); tr.append((A,m,d,Y))
    A=graph(80,rng); m,d=draw(80); X,Y=swing(A,m,d,rng); steps=40; res={}
    def lib(name,scale,**k):
        seqs=[GraphSnapshotSequence.from_arrays(y if not k.get('chan') else np.concatenate([y,np.broadcast_to(np.stack([1/mm,dd/mm],-1),(len(y),len(mm),2))],-1),edges(a),edge_weight=scale_by_node(edges(a),torch.tensor(1/mm)) if scale else None,dtype=torch.float64) for a,mm,dd,y in tr]
        opt={q:v for q,v in k.items() if q!='chan'}
        best=None
        for hops in (1,2):
            for r in (1e-8,1e-4):
                mod=GraphDMDBaseline(adjacency='laplacian',filter_degree=hops,ridge=r,**opt).fit(seqs)
                y=Y if not k.get('chan') else np.concatenate([Y,np.broadcast_to(np.stack([1/m,d/m],-1),(len(Y),80,2))],-1)
                g=GraphSnapshotSequence.from_arrays(y,edges(A),edge_weight=scale_by_node(edges(A),torch.tensor(1/m)) if scale else None,dtype=torch.float64)
                F=np.stack([s.x.numpy() for s in mod.predict(g[0],steps)])[...,:2]; e=rel(F,X[1:steps+1])
                best=e if best is None or not best<e else best     # best on the test: favours the rivals
        res[name]=best
    lib('shared',False); lib('scale_by_node (inertia)',True); lib('constants as channels, quadratic',False,chan=True,dictionary='quadratic')
    basis=[lambda q:np.ones(len(q[0])),lambda q:1/q[0],lambda q:q[1]/q[0]]
    data=[(a,(mm,dd),y) for a,mm,dd,y in tr]
    for hops in (1,2): 
        K=fit_mod(data,basis,hops); res[f'modulated by 1/m and d/m, {hops} hop']=rel(roll(K,Y[0],A,(m,d),basis,hops,steps)[1:],X[1:steps+1])
    own=[lambda q:np.ones(len(q[0]))]; K=fit_mod([(A,(m,d),Y[:30])],own,1)
    return res
# ---------- (b) network whose inputs multiply the state: heat exchange with controlled flow at every node
def heat(A,rng,T=150,dt=0.2,noise=0.01,u=None):
    n=len(A); 
    if u is None: u=np.repeat(rng.uniform(0,1,(T//8+1,n)),8,0)[:T]
    q=np.repeat(rng.uniform(0,1,(T//12+1,n)),12,0)[:T]; x=rng.uniform(0,3,n); X=[x]; Lp=np.diag(A.sum(1))-A
    for t in range(T-1):
        y=x
        for _ in range(20): y=y+dt/20*(-0.1*y-0.15*Lp@y-1.0*u[t]*y+1.5*q[t])
        x=y; X.append(x)
    X=np.stack(X)[...,None]; return X, X+noise*rng.normal(size=X.shape), np.stack([u,q],-1)
def pilot_b(seed):
    rng=np.random.default_rng(seed); tr=[]
    for _ in range(6): A=graph(20,rng); tr.append((A,)+heat(A,rng))
    A=graph(60,rng); X,Y,U=heat(A,rng); steps=60; res={}
    def L(a): return np.diag(a.sum(1))-a
    def D(Y,U,a,bil):
        c=[np.ones_like(Y[...,0]),Y[...,0],Y[...,0]@L(a),Y[...,0]@L(a)@L(a),U[...,0],U[...,1]]
        if bil: c+= [U[...,0]*Y[...,0],U[...,0]*U[...,1],U[...,0]*(Y[...,0]@L(a)),U[...,0]**2]
        if bil>1: c+=[U[...,0]**2*Y[...,0]]
        return np.stack(c,-1)
    for name,bil in (('additive inputs',0),('inputs times state',1),('and u^2 x',2)):
        P=np.concatenate([D(y[:-1],u[:-1],a,bil).reshape(-1,D(y[:1],u[:1],a,bil).shape[-1]) for a,_,y,u in tr]); Q=np.concatenate([y[1:].reshape(-1) for a,_,y,u in tr])
        K=np.linalg.lstsq(P,Q,rcond=None)[0]; x=Y[0]; F=[]
        for t in range(steps): x=(D(x[None],U[t:t+1],A,bil)@K)[0][:,None]; F.append(x)
        F=np.stack(F); V=X[1:steps+1]; res[name]=float(((F-V)**2).sum()/((V-V.mean())**2).sum())
    seqs=[]
    for a,_,y,u in tr: seqs.append(GraphSnapshotSequence.from_arrays(y,edges(a),control_inputs=u,dtype=torch.float64) if True else None)
    best=9e9
    for dic in ('affine','quadratic'):
        m=GraphDMDBaseline(adjacency='laplacian',filter_degree=2,dictionary=dic).fit(seqs); g=GraphSnapshotSequence.from_arrays(Y,edges(A),dtype=torch.float64)
        F=np.stack([s.x.numpy() for s in m.predict(g[0],steps,controls=torch.tensor(U[:steps]))]); V=X[1:steps+1]; best=min(best,float(((F-V)**2).sum()/((V-V.mean())**2).sum()))
    res['library today, best of affine and quadratic']=best
    return res
if __name__=='__main__':
    for sp in (0.2,0.7):
        R=[pilot_a(s,sp) for s in range(5)]; print(f'(a) swing, constants spread by factor {np.exp(2*sp):.1f}; median relative squared error over 40 steps, 5 seeds')
        for k in R[0]: print(f'   {k:40s} {np.median([r[k] for r in R]):.4g}   range {min(r[k] for r in R):.3g} to {max(r[k] for r in R):.3g}',flush=True)
    R=[pilot_b(s) for s in range(5)]; print('(b) heat network, flow multiplies temperature, 60 steps')
    for k in R[0]: print(f'   {k:40s} {np.median([r[k] for r in R]):.4g}   range {min(r[k] for r in R):.3g} to {max(r[k] for r in R):.3g}')
