"""Whole-forecast fits on simulated networks and on real traffic (PEMS07), against what the library offers today."""
import sys, warnings; from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]; sys.path.insert(0,str(ROOT/'benchmarks/size_transfer'))
import common as c, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence, select_graph_dmd
from koopman_graph.baselines import GraphRateBaseline
def rollout(M,x0,lam,steps):   # one hop, Laplacian: every graph mode moves on its own
    d=x0.shape[-1]; F=M[:,:d]+lam[:,None,None]*M[:,d:2*d]; x=x0[...,None]; out=[]
    for _ in range(steps): x=F@x; out.append(x[...,0])
    return torch.stack(out)
def whole(recs,K0,horizon,iters=100):
    data=[]
    for e,y in recs:
        lam,V=np.linalg.eigh(c.laplacian(e,y.shape[1]).toarray()); z=torch.tensor(np.einsum('nk,tnd->tkd',V,y)); data.append((torch.tensor(lam),z))
    s=torch.cat([z.reshape(-1,z.shape[-1]) for _,z in data]).std(0); M=K0.clone().requires_grad_(True); opt=torch.optim.LBFGS([M],max_iter=iters,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); L=0
        for lam,z in data:
            for a in range(0,len(z)-horizon,max(1,horizon//2)): L=L+((rollout(M,z[a],lam,horizon)-z[a+1:a+horizon+1])/s).square().mean()
        L.backward(); return L
    opt.step(loss); M=M.detach(); return M if torch.isfinite(M).all() else K0
def sim(a):
    system,family,noise,seed=a; warnings.simplefilter('ignore'); torch.set_num_threads(1); dt=c.SYSTEMS[system]; n=40; base=11_000_000+1000*seed
    recs=[(e:=c.make_graph(family,n,base+k),c.add_noise(c.simulate(system,e,n,base+k),noise,base+k)) for k in range(6)]
    e=c.make_graph(family,80,base+90); X=c.simulate(system,e,80,base+90); x0=c.add_noise(X,noise,base+90)[0]; r={}
    seqs=[GraphSnapshotSequence.from_arrays(y,torch.tensor(q.copy()),dtype=torch.float64) for q,y in recs]; g=GraphSnapshotSequence.from_arrays(x0[None],torch.tensor(e.copy()),dtype=torch.float64)[0]
    for nm,mk in (('one step',lambda:GraphDMDBaseline(time_step=dt,adjacency='laplacian',dictionary='linear')),('one step, noise corrected',lambda:GraphDMDBaseline(time_step=dt,adjacency='laplacian',dictionary='linear',correct_noise=True)),('rates',lambda:GraphRateBaseline(time_step=dt,adjacency='laplacian',dictionary='linear'))):
        m=mk().fit(seqs); r[nm]=c.relative_error(np.stack([q.x.numpy() for q in m.predict(g,c.STEPS)]),X[1:])
        if nm=='one step': K0=torch.cat([m.operator.K_self,m.operator._coupling_factors()[0].K],1).detach().double()
    lam,V=np.linalg.eigh(c.laplacian(e,80).toarray()); z0=torch.tensor(V.T@x0)
    for h in (5,c.STEPS):
        M=whole(recs,K0,h); r[f'whole forecast, {h} steps']=c.relative_error(np.einsum('nk,tkd->tnd',V,rollout(M,z0,torch.tensor(lam),c.STEPS).numpy()),X[1:])
    return a,r
def traffic():
    X=np.load(ROOT/'data/pems07/raw/PEMS07.npz')['data'][...,0].astype(float); W,L,H=2016,12,12; print('PEMS07, 150 sensors, mean absolute error over 12 steps, weekly profile removed')
    for draw in range(3):
        Y=X[:,np.random.default_rng(draw).choice(X.shape[1],150,replace=False)]; P=np.stack([Y[k:4*W:W].mean(0) for k in range(W)]); D=Y-P[np.arange(len(Y))%W]; R=torch.tensor(D[:4*W]); sd=R.std(); R=R/sd
        A=torch.stack([R[L-1-j:len(R)-1-j] for j in range(L)],-1).reshape(-1,L); b=R[L:].reshape(-1); K=torch.linalg.solve(A.T@A+1e-6*len(A)*torch.eye(L,dtype=A.dtype),A.T@b)
        def roll(K,D,t):
            w=torch.stack([D[t-j] for j in range(L)],-1); o=[]
            for _ in range(H): y=w@K; o.append(y); w=torch.cat([y[...,None],w[...,:-1]],-1)
            return torch.stack(o)
        t=torch.arange(L,4*W-H,7); T=torch.stack([R[t+h] for h in range(1,H+1)]); M=K.clone().requires_grad_(True); opt=torch.optim.LBFGS([M],max_iter=60,line_search_fn='strong_wolfe')
        def loss(): opt.zero_grad(); l=(roll(M,R,t)-T).square().mean(); l.backward(); return l
        opt.step(loss); Dt=torch.tensor(D); te=torch.arange(5*W,8*W,3); TT=torch.stack([Dt[te+h] for h in range(1,H+1)]); print('   sensors drawn with seed',draw,{k:round(float((roll(v,Dt,te)-TT).abs().mean()),3) for k,v in (('one step',K),('whole forecast',M.detach()))},flush=True)
if __name__=='__main__':
    traffic(); jobs=[(s,f,z,k) for s in c.SYSTEMS for f in ('mesh','hubs-2.5') for z in (.01,.05,.1) for k in range(4)]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(sim,jobs))
    for z in (.01,.05,.1):
        print(f'simulated, noise {z:g}: median relative squared error on unseen graphs of twice the size, and failures (error above 1)')
        for s in c.SYSTEMS:
            v=[r for a,r in R if a[0]==s and a[2]==z]; print(f'   {s:10s}',{k:f'{np.median([q[k] for q in v]):.3g} ({sum(not q[k]<1 for q in v)})' for k in v[0]},flush=True)
