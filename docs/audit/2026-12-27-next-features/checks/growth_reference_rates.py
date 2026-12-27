"""Would the repaired growth check notice the failures of GraphRateBaseline in stable_rates.py? Same 20 cases (swing equation)."""
from stable_rates import *
from growth_reference_gaps import pairs
from koopman_graph.baselines.growth import grows_beyond_training as grows
def check(job):
    name,system,seed=job; warnings.simplefilter('ignore'); torch.set_num_threads(1)
    edges,dt=topology.load_networks()[name],c.SYSTEMS[system]; base=7_000_000+1000*(10*list(c.SYSTEMS).index(system)+seed); size=int(edges.max())+1; whole=c.simulate(system,edges,size,base); seqs=[]
    for k in range(c.TRAIN_GRAPHS):
        nodes=np.asarray(topology.piece(edges,base+k,None)[0]); y=c.add_noise(whole[:,nodes],0.01,base+k); inside=np.zeros(size,bool); inside[nodes]=True; keep=inside[edges[0]]; out=np.unique(edges[1][keep&~inside[edges[1]]]).astype(int)
        every=np.r_[nodes,out].astype(int); pos=-np.ones(size,int); pos[every]=np.arange(len(every)); both=(pos[edges[0]]>=0)&(pos[edges[1]]>=0)&(inside[edges[0]]|inside[edges[1]])
        x=np.zeros((len(y),len(every),y.shape[-1])); x[:,:len(nodes)]=y; m=np.zeros((len(y),len(every)),bool); m[:,:len(nodes)]=True; seqs.append(GraphSnapshotSequence.from_arrays(x,torch.tensor(pos[edges[:,both]]),observation_masks=m,dtype=torch.float64))
    truth=c.simulate(system,edges,size,base+200); start=c.add_noise(truth,0.01,base+200)[0]; g=GraphSnapshotSequence.from_arrays(start[None],torch.tensor(edges),dtype=torch.float64)[0]
    mod=GraphRateBaseline(time_step=dt,adjacency='laplacian',dictionary='linear').fit(seqs); err=c.relative_error(np.stack([s.x.numpy() for s in mod.predict(g,c.STEPS)]),truth[1:])
    here,train,seen=mod._radius(mod._known_graphs([g],1)[0]),mod._training_radius(),pairs(seqs); return job,err,grows(here,train,c.STEPS),grows(here,min(train,seen),c.STEPS),here,train,seen
if __name__=='__main__':
    nets=topology.load_networks(); jobs=[(n,'swing',k) for n in nets if nets[n].max()<1500 for k in range(1,6)]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(check,jobs))
    bad=[r for r in R if not r[1]<1]; good=[r for r in R if r[1]<1]; print(f'{len(bad)} of {len(R)} failed; noticed today {sum(r[2] for r in bad)}, after the repair {sum(r[3] for r in bad)} | {len(good)} good, false alarms today {sum(r[2] for r in good)}, after {sum(r[3] for r in good)}')
    for r in bad: print('  ',r[0],'error %.3g, radius here %.4g, training %.4g, recordings %.4g'%(r[1],*r[4:]),'noticed' if r[3] else 'missed')
