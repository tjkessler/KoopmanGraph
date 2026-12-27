"""Reference for the growth check: the model on the training graphs (today), or what the recordings did (proposed)."""
import sys, warnings, math; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[4]/'benchmarks/size_transfer'))
import common as c, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.baselines.growth import grows_beyond_training
def observed(seqs):
    """largest growth per step of the readings around their mean, over any stretch of at least a quarter of a recording"""
    best=1.0
    for s in seqs:
        x=torch.stack([q.x for q in s.snapshots]).double(); m=s.observation_masks; ok=torch.ones(x.shape[:2],dtype=bool) if m is None else m.reshape(len(x),-1)
        keep=ok.all(0); v=(x[:,keep]-x[:,keep].mean((0,1))).flatten(1).norm(dim=1); T=len(v)
        for a in range(T):
            for b in range(a+max(1,T//4),T):
                if v[a]>0: best=max(best,float((v[b]/v[a])**(1/(b-a))))
    return best
def job(a):
    system,family,seed,miss,delays,dic,hops=a; warnings.simplefilter('ignore'); torch.set_num_threads(1); dt=c.SYSTEMS[system]; n=60; tr=[]
    for k in range(5):
        e=c.make_graph(family,n,1000*seed+k); y=c.add_noise(c.simulate(system,e,n,1000*seed+k),0.01,1000*seed+k); m=None
        if miss: hub=np.bincount(e[0]).argmax(); m=np.ones(y.shape[:2],bool); m[:,hub]=False; y=y.copy(); y[:,hub]=0
        tr.append(GraphSnapshotSequence.from_arrays(y,torch.tensor(e.copy()),observation_masks=m,dtype=torch.float64))
    e=c.make_graph(family,n,1000*seed+77); X=c.simulate(system,e,n,1000*seed+77); st=c.add_noise(X,0.01,1000*seed+77); g=GraphSnapshotSequence.from_arrays(st[:delays],torch.tensor(e.copy()),dtype=torch.float64)
    try: mod=GraphDMDBaseline(time_step=dt,adjacency='laplacian',delays=delays,dictionary=dic,filter_degree=hops).fit(tr)
    except Exception as ex: return a,None
    steps=len(X)-delays; F=np.stack([q.x.numpy() for q in mod.predict(g[delays-1],steps,history=[g[i] for i in range(delays-1)] or None)]); err=c.relative_error(F,X[delays:])
    r=mod.growth(g[0],steps=steps); return a,(err,grows_beyond_training(r.spectral_radius,r.training_spectral_radius,steps),grows_beyond_training(r.spectral_radius,observed(tr),steps),r.spectral_radius,r.training_spectral_radius,observed(tr))
if __name__=='__main__':
    import inspect; print(inspect.signature(c.make_graph)); fams=[f for f in sys.argv[1].split(',')]
    jobs=[(s,f,k,m,d,q,h) for s in c.SYSTEMS for f in fams for k in range(3) for m in (False,True) for d,q,h in ((1,'affine',1),(2,'affine',1),(1,'quadratic',1),(1,'affine',2))]
    with ProcessPoolExecutor(5) as ex: R=[r for r in ex.map(job,jobs) if r[1] is not None]
    print(len(R),'runs of',len(jobs))
    for m in (False,True):
        Q=[r for r in R if r[0][3]==m]; bad=[r for r in Q if not r[1][0]<1]; good=[r for r in Q if r[1][0]<1]
        print('hub without sensor' if m else 'all sensors',f': {len(bad)} failed forecasts (error above 1): warned today {sum(r[1][1] for r in bad)}, proposed {sum(r[1][2] for r in bad)} | {len(good)} good: false alarms today {sum(r[1][1] for r in good)}, proposed {sum(r[1][2] for r in good)}')
        very=[r for r in Q if not r[1][0]<10]; print('    error above 10:',len(very),'today',sum(r[1][1] for r in very),'proposed',sum(r[1][2] for r in very))
        print('    false alarms:',[(r[0],'%.2g'%r[1][0],*('%.3g'%v for v in r[1][3:])) for r in good if r[1][2]][:6])
