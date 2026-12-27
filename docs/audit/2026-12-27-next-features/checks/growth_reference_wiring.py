"""The growth check on whole networks after fits to recorded parts, with unrecorded neighbors marked as missing.

Compares today's reference (the model on its training graphs) with the growth seen in the recordings.
"""
import warnings
from growth_reference import observed
from partial_network import *
from koopman_graph.baselines.growth import grows_beyond_training
def cell3(job):
    name,system,seed=job; warnings.simplefilter('ignore'); torch.set_num_threads(1)
    edges,dt=topology.load_networks()[name],c.SYSTEMS[system]; base=9_000_000+1000*(10*list(c.SYSTEMS).index(system)+seed); size=int(edges.max())+1; whole=c.simulate(system,edges,size,base); B=[]
    for k in range(c.TRAIN_GRAPHS):
        nodes=np.asarray(topology.piece(edges,base+k,None)[0]); y=c.add_noise(whole[:,nodes],0.01,base+k)
        inside=np.zeros(size,bool); inside[nodes]=True; keep=inside[edges[0]]; out=np.unique(edges[1][keep&~inside[edges[1]]]); every=np.r_[nodes,out].astype(int); pos=-np.ones(size,int); pos[every]=np.arange(len(every))
        both=(pos[edges[0]]>=0)&(pos[edges[1]]>=0)&(inside[edges[0]]|inside[edges[1]]); x=np.zeros((len(y),len(every),y.shape[-1])); x[:,:len(nodes)]=y; m=np.zeros((len(y),len(every)),bool); m[:,:len(nodes)]=True
        B.append(GraphSnapshotSequence.from_arrays(x,torch.tensor(pos[edges[:,both]]),observation_masks=m,dtype=torch.float64))
    truth=c.simulate(system,edges,size,base+200); start=c.add_noise(truth,0.01,base+200)[0]; g=GraphSnapshotSequence.from_arrays(start[None],torch.tensor(edges),dtype=torch.float64)[0]; seen=observed(B); r={}
    for cls in (GraphDMDBaseline,GraphRateBaseline):
        mod=cls(time_step=dt,adjacency='laplacian',dictionary='linear').fit(B); err=c.relative_error(np.stack([s.x.numpy() for s in mod.predict(g,c.STEPS)]),truth[1:])
        a,b=mod._radius(mod._known_graphs([g],1)[0]),mod._training_radius()
        r[cls.__name__]=(err,grows_beyond_training(a,b,c.STEPS),grows_beyond_training(a,seen,c.STEPS),a,b,seen)
    return job,r
if __name__=='__main__':
    nets=topology.load_networks(); jobs=[(n,s,k) for n in nets if nets[n].max()<1500 for s in c.SYSTEMS for k in range(3)]
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(cell3,jobs))
    for cls in ('GraphDMDBaseline','GraphRateBaseline'):
        v=[r[cls] for _,r in res]; bad=[x for x in v if not x[0]<1]; good=[x for x in v if x[0]<1]
        print(f'{cls}: {len(bad)} of {len(v)} forecasts failed; warned today {sum(x[1] for x in bad)}, with the growth of the recordings {sum(x[2] for x in bad)} | {len(good)} good: false alarms today {sum(x[1] for x in good)}, then {sum(x[2] for x in good)}')
        print('   missed:',[(j,'error %.3g, here %.4g, training %.4g, recordings %.4g'%(r[cls][0],*r[cls][3:])) for j,r in res if not r[cls][0]<1 and not r[cls][2]][:5]); print('   false:',[(j,'error %.3g, here %.4g, recordings %.4g'%(r[cls][0],r[cls][3],r[cls][5])) for j,r in res if r[cls][0]<1 and r[cls][2]][:5])
