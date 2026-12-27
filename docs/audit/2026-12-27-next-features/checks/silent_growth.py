"""Minimal: heat spreads on a network with one hub whose sensor is missing. Public API only."""
import warnings, numpy as np, torch
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence, select_graph_dmd
from koopman_graph.baselines import GraphRateBaseline
from scipy.linalg import expm
torch.set_num_threads(1)
def network(n,hub,rng):
    e={(int(rng.integers(max(0,i-4),i)),i) for i in range(2,n) if i>1}|{(0,1),(1,2)}
    for j in rng.choice(np.arange(1,n),hub,replace=False): e.add((0,int(j)))
    A=np.zeros((n,n))
    for a,b in e:
        if a!=b: A[a,b]=A[b,a]=1
    return A
def record(A,steps,rng,dt=0.1,noise=0.01):
    M=expm(-dt*(np.diag(A.sum(1))-A)); x=rng.normal(size=len(A)); X=[x]
    for _ in range(steps): X.append(M@X[-1])
    X=np.stack(X); return X, X+noise*rng.normal(size=X.shape)
def seq(A,Y,mask=None):
    i,j=np.nonzero(A); m=None if mask is None else np.broadcast_to(mask,Y.shape).copy()
    Y=np.where(m,Y,0.0) if m is not None else Y
    return GraphSnapshotSequence.from_arrays(Y[...,None],np.stack([i,j]),observation_masks=m,dtype=torch.float64)
def caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); r=f(); return r,[type(q.message).__name__+': '+str(q.message)[:110] for q in w]
print('seed | hub degree | sensor of hub | radius here / training | largest true value | largest forecast | warnings in fit and predict')
for seed in range(6):
    for hub in (40,):
        rng=np.random.default_rng(seed); A=network(80,hub,rng); recs=[record(A,30,rng) for _ in range(5)]; truth,start=record(A,20,rng)
        for mask in (None,np.arange(80)!=0):
            for cls in (GraphDMDBaseline,GraphRateBaseline):
                m,wf=caught(lambda:cls(time_step=0.1,adjacency='laplacian').fit([seq(A,Y,mask) for _,Y in recs]))
                F,wp=caught(lambda:m.predict(seq(A,start)[0],20)); g=m.growth(seq(A,start)[0],steps=20)
                print(seed,int(A.sum(1).max()),'missing' if mask is not None else 'present',cls.__name__,f'{g.spectral_radius:.3g} / {g.training_spectral_radius:.3g}',f'{abs(truth).max():.2f}',f'{float(F[-1].x.abs().max()):.3g}',wf+wp)
print('\nselect_graph_dmd with target')
for seed in range(3):
    rng=np.random.default_rng(seed); A=network(80,40,rng); recs=[record(A,30,rng) for _ in range(5)]; truth,start=record(A,20,rng); mask=np.arange(80)!=0
    r,w=caught(lambda:select_graph_dmd([seq(A,Y,mask) for _,Y in recs],target=seq(A,start)[0],time_step=0.1))
    F,wp=caught(lambda:r.model.predict(seq(A,start)[0],20,history=[seq(A,truth)[0]]*(r.model.delays-1) or None)); print(seed,r.settings,'held-out error %.2g'%r.error,'rejected',r.rejected,'largest forecast %.3g'%float(F[-1].x.abs().max()),w+wp)
