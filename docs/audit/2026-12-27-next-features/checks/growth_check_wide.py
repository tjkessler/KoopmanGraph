"""The growth check of the library on 796 fits and 1,816 forecasts: linear systems, epidemics, five simulated systems, traffic.

Compares the check with the one of version 0.21, which knew the training graphs only. Run it with the name of a family
(linear, epidemic, systems, traffic) or without one for all of them.
"""
import sys, warnings, math; from pathlib import Path; W=str(Path(__file__).resolve().parents[4])
sys.path.insert(0,W+'/benchmarks/size_transfer'); sys.path.insert(0,str(Path(__file__).parent))
import numpy as np, torch, common as c
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import expm
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.baselines import GraphRateBaseline
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.datasets import EpidemicNetworkBenchmark
from growth_reference_growing import KINDS, tree, seq
def record(name,m,tr,g,V,steps,hist=None):
    from koopman_graph.baselines.growth import grows_beyond_training as G
    F=np.stack([q.x.numpy() for q in m.predict(g,steps,history=hist)]); e=float(((F-V)**2).sum()/((V-V.mean((0,1)))**2).sum()); hold=float(((g.x.numpy()[None]-V)**2).sum()/((V-V.mean((0,1)))**2).sum()); r=m.growth(g,steps=steps); a=(r.spectral_radius,r.training_spectral_radius,steps)
    return dict(name=name,err=e if math.isfinite(e) else math.inf,hold=hold,here=a[0],train=a[1],rec=r.recorded_growth,steps=steps,new=r.grows,old=G(*a),guard_new=G(*a,recorded=r.recorded_growth,limit=1.5),guard_old=G(*a,limit=1.5))
def linear(a):
    kind,seed,ht,hg,silent,d,dic,cls=a; start,own,rest=KINDS[kind]; rng=np.random.default_rng([seed,ht,hg,silent]); dt=.1
    def rec(A,T):
        n=len(A); M=expm(dt*(own*np.eye(n)-(np.diag(A.sum(1))-A))); X=[start(n,rng)-rest]
        for _ in range(T): X.append(M@X[-1])
        X=np.stack(X)[...,None]+rest; return X,X+.01*X.std()*rng.normal(size=X.shape)
    tr=[]
    for _ in range(5): A=tree(40,rng,ht); tr.append(seq(A,rec(A,30)[1],silent))
    A=tree(100,rng,hg); X,Y=rec(A,20+d-1); g=seq(A,Y); m=cls(adjacency='laplacian',time_step=dt,delays=d,dictionary=dic).fit(tr) if cls is GraphDMDBaseline else cls(adjacency='laplacian',time_step=dt,dictionary=dic).fit(tr)
    return [record(f'{kind}{" silent hub" if silent else ""}',m,tr,g[d-1],X[d:],20,[g[i] for i in range(d-1)] or None)]
def epidemic(a):
    adj,d,dic,seed,n,hops=a; gen=lambda n,p,s,T=40:EpidemicNetworkBenchmark.generate(topology='small_world',num_nodes=n,num_timesteps=T,patient_zero=p,seed=s)
    tr=[gen(40,p,10*seed+k) for k,p in enumerate((.05,.1,.2,.3))]; m=GraphDMDBaseline(dictionary=dic,adjacency=adj,delays=d,filter_degree=hops).fit(tr); te=gen(n,.15,900+seed); out=[]
    for steps in (10,20,30):
        for s0 in (d-1,8): out.append(record(f'epidemic {dic}',m,tr,te[s0],np.stack([te[s0+k].x.numpy() for k in range(1,min(steps,39-s0)+1)]),min(steps,39-s0),[te[s0-d+1+i] for i in range(d-1)] or None))
    return out
def systems(a):
    s,f,seed,d,dic,h,adj=a; dt=c.SYSTEMS[s]; mk=lambda n,k:(e:=c.make_graph(f,n,k),c.simulate(s,e,n,k)); tr=[]
    for k in range(5): e,X=mk(50,100*seed+k); tr.append(GraphSnapshotSequence.from_arrays(c.add_noise(X,.02,100*seed+k),torch.tensor(e.copy()),dtype=torch.float64))
    m=GraphDMDBaseline(time_step=dt,adjacency=adj,delays=d,dictionary=dic,filter_degree=h).fit(tr); out=[]
    for n in (50,200): e,X=mk(n,100*seed+50+n); Y=c.add_noise(X,.02,7+seed); g=GraphSnapshotSequence.from_arrays(Y,torch.tensor(e.copy()),dtype=torch.float64); out.append(record(f'{s} {dic}',m,tr,g[d-1],X[d:],len(X)-d,[g[i] for i in range(d-1)] or None))
    return out
def traffic(a):
    name,d,dic,h,adj=a
    p=torch.load(f'{W}/data/{name}/traffic.pt',weights_only=False); x=p['speeds'].double()[:,:150]; e=p['edge_index']; k=(e<150).all(0); w=p.get('edge_weight'); x=(x-x.mean())/x.std(); s=GraphSnapshotSequence.from_arrays(x,e[:,k],edge_weight=None if w is None else w[k],dtype=torch.float64)
    tr=[s.slice(0,200)]; m=GraphDMDBaseline(adjacency=adj,delays=d,dictionary=dic,filter_degree=h).fit(tr); return [record(f'traffic {name} {dic}',m,tr,s[t],x[t+1:t+1+H].numpy(),H,[s[t-d+1+i] for i in range(d-1)] or None) for t in (205,230,250) for H in (12,36)]
def run(j):
    warnings.simplefilter('ignore'); torch.set_num_threads(1); f,a=j
    try: return globals()[f](a)
    except Exception as e: return [dict(name='ERROR '+f,msg=str(e)[:200])]
if __name__=='__main__':
    J=[('linear',(k,s,h,t,q,d,dic,cls)) for k in KINDS for s in range(4) for h,t,q in ((0,0,False),(0,30,False),(25,30,False),(25,25,True),(25,30,True)) for d,dic,cls in ((1,'affine',GraphDMDBaseline),(2,'affine',GraphDMDBaseline),(1,'quadratic',GraphDMDBaseline),(1,'affine',GraphRateBaseline))]
    J+=[('epidemic',(adj,d,dic,s,n,h)) for adj in ('random_walk','laplacian') for d in (1,2) for dic in ('affine','quadratic') for s in range(3) for n in (40,200) for h in (1,2)]
    J+=[('systems',(s,f,k,d,dic,h,adj)) for s in c.SYSTEMS for f in ('mesh','hubs-2.5') for k in range(2) for d,dic in ((1,'affine'),(2,'quadratic'),(1,'quadratic')) for h in (1,2) for adj in ('laplacian','random_walk')]
    J+=[('traffic',(n,d,dic,h,adj)) for n in ('metr_la','pems_bay','pems07') for d in (1,4,12) for dic in ('affine','quadratic') if not (d==12 and dic=='quadratic') for h in (1,2) for adj in ('random_walk','laplacian')]
    J=[j for j in J if len(sys.argv)<2 or j[0]==sys.argv[1]]
    with ProcessPoolExecutor(4) as ex: R=[r for v in ex.map(run,J,chunksize=4) for r in v]
    R=[r for r in R if 'err' in r]; bad=[r for r in R if not r['err']<max(1,r['hold'])]; good=[r for r in R if r['err']<max(1,r['hold'])]; big=[r for r in R if not r['err']<10]
    print(len(J),'fits,',len(R),'forecasts. Failed: worse than the mean and than the last value. Exploded: error above 10')
    for k,label in (('old','predict, version 0.21'),('new','predict, now'),('guard_old','search, version 0.21'),('guard_new','search, now')): print(f'{label:24s} exploded {sum(r[k] for r in big)}/{len(big)}, failed {sum(r[k] for r in bad)}/{len(bad)}, false alarms {sum(r[k] for r in good)}/{len(good)}')
