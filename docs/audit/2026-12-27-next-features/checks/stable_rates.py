"""Do today's least-squares classes stay bounded on whole networks, compared with the dissipative fit of the paper?"""
import sys, warnings, time
W=str(__import__('pathlib').Path(__file__).resolve().parents[4]/'benchmarks/size_transfer')
sys.path.insert(0,W)
import common as c, topology, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from koopman_graph import GraphSnapshotSequence, GraphDMDBaseline
from koopman_graph.baselines import GraphRateBaseline
def cell(job):
    name,system,seed=job; warnings.simplefilter('ignore'); torch.set_num_threads(1)
    edges,dt=topology.load_networks()[name],c.SYSTEMS[system]; base=7_000_000+1000*(10*list(c.SYSTEMS).index(system)+seed)
    size=int(edges.max())+1; deg=np.bincount(edges[0],minlength=size); whole=c.simulate(system,edges,size,base)
    seqs,obs=[],[]
    for k in range(c.TRAIN_GRAPHS):
        nodes,links=topology.piece(edges,base+k,None); nodes=np.asarray(nodes)
        y=c.add_noise(whole[:,nodes],0.01,base+k); known=np.bincount(links[0],minlength=len(nodes))
        obs.append(c.Observed(links,y,known==deg[nodes]))
        # the same piece for the library: neighbours that were not recorded are nodes without a reading
        inside=np.zeros(size,bool); inside[nodes]=True; keep=inside[edges[0]]; out=np.unique(edges[1][keep&~inside[edges[1]]]) if (keep&~inside[edges[1]]).any() else np.array([],int)
        every=np.r_[nodes,out]; pos=-np.ones(size,int); pos[every]=np.arange(len(every))
        both=(pos[edges[0]]>=0)&(pos[edges[1]]>=0)&(inside[edges[0]]|inside[edges[1]])
        x=np.zeros((len(y),len(every),y.shape[-1])); x[:,:len(nodes)]=y; m=np.zeros((len(y),len(every)),bool); m[:,:len(nodes)]=True
        seqs.append(GraphSnapshotSequence.from_arrays(x,torch.tensor(pos[edges[:,both]]),observation_masks=m,dtype=torch.float64))
    truth=c.simulate(system,edges,size,base+200); start=c.add_noise(truth,0.01,base+200)[0]; g=GraphSnapshotSequence.from_arrays(start[None],torch.tensor(edges),dtype=torch.float64)[0]
    r={}
    for nm,mk in (('GraphDMDBaseline',lambda:GraphDMDBaseline(time_step=dt,adjacency='laplacian',dictionary='linear')),('GraphRateBaseline',lambda:GraphRateBaseline(time_step=dt,adjacency='laplacian',dictionary='linear'))):
        try:
            mod=mk().fit(seqs)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); F=np.stack([s.x.numpy() for s in mod.predict(g,c.STEPS)]); warned=any('grow' in str(q.message) for q in w)
            r[nm]=c.relative_error(F,truth[1:]); r[nm+' warned']=warned
        except Exception as e: r[nm]=float('nan'); r[nm+' warned']=str(e)[:80]
    r['dissipative (benchmark code)']=c.relative_error(c.LocalDissipative(obs,dt).forecast(start,edges),truth[1:])
    r['plain rate (benchmark code)']=c.relative_error(c.LocalRate(obs,dt).forecast(start,edges),truth[1:])
    return job,size,r
if __name__=='__main__':
    nets=topology.load_networks(); print({k:(int(v.max())+1,int(np.bincount(v[0]).max())) for k,v in nets.items()},list(c.SYSTEMS)); 
    seeds=int(sys.argv[1]); systems=sys.argv[2].split(',') if len(sys.argv)>2 else list(c.SYSTEMS); jobs=[(n,s,k) for n in nets if nets[n].max()<1500 for s in systems for k in range(1,seeds+1)]
    t=time.time()
    with ProcessPoolExecutor(6) as ex: res=list(ex.map(cell,jobs))
    print(len(jobs),'cells',round(time.time()-t),'s')
    for s in systems:
        R=[r for j,_,r in res if j[1]==s]
        for k in ('GraphDMDBaseline','GraphRateBaseline','plain rate (benchmark code)','dissipative (benchmark code)'):
            v=np.array([r[k] for r in R]); print(f'{s:12s} {k:32s} failed {(~(v<1)).sum():2d}/{len(v)}  median {np.nanmedian(v):.3g}',('warned %d'%sum(r[k+" warned"] is True for r in R)) if k+' warned' in R[0] else '')
    print([ (j,r) for j,_,r in res if isinstance(r['GraphRateBaseline warned'],str)][:2])
