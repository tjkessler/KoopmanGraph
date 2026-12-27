"""Only a part of a network was recorded: leave the rest out (natural), or add unrecorded neighbours as nodes without readings."""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stable_rates import *
def cell2(job):
    name,system,seed=job; warnings.simplefilter('ignore'); torch.set_num_threads(1)
    edges,dt=topology.load_networks()[name],c.SYSTEMS[system]; base=8_000_000+1000*(10*list(c.SYSTEMS).index(system)+seed); size=int(edges.max())+1; whole=c.simulate(system,edges,size,base); A,B=[],[]
    for k in range(c.TRAIN_GRAPHS):
        nodes,links=topology.piece(edges,base+k,None); nodes=np.asarray(nodes); y=c.add_noise(whole[:,nodes],0.01,base+k)
        A.append(GraphSnapshotSequence.from_arrays(y,torch.tensor(links.copy()),dtype=torch.float64))
        inside=np.zeros(size,bool); inside[nodes]=True; keep=inside[edges[0]]; out=np.unique(edges[1][keep&~inside[edges[1]]]); every=np.r_[nodes,out].astype(int); pos=-np.ones(size,int); pos[every]=np.arange(len(every))
        both=(pos[edges[0]]>=0)&(pos[edges[1]]>=0)&(inside[edges[0]]|inside[edges[1]]); x=np.zeros((len(y),len(every),y.shape[-1])); x[:,:len(nodes)]=y; m=np.zeros((len(y),len(every)),bool); m[:,:len(nodes)]=True
        B.append(GraphSnapshotSequence.from_arrays(x,torch.tensor(pos[edges[:,both]]),observation_masks=m,dtype=torch.float64))
    truth=c.simulate(system,edges,size,base+200); start=c.add_noise(truth,0.01,base+200)[0]; g=GraphSnapshotSequence.from_arrays(start[None],torch.tensor(edges),dtype=torch.float64)[0]; r={}
    for nm,cls,adj in (('rate, laplacian',GraphRateBaseline,'laplacian'),('step, laplacian',GraphDMDBaseline,'laplacian'),('step, random_walk',GraphDMDBaseline,'random_walk')):
        for lab,d in (('part only',A),('unrecorded neighbours marked',B)):
            m=cls(time_step=dt,adjacency=adj,dictionary='linear').fit(d)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); F=np.stack([s.x.numpy() for s in m.predict(g,c.STEPS)])
            r[nm+', '+lab]=(c.relative_error(F,truth[1:]),any('Modes grow' in str(q.message) for q in w))
    return job,r
if __name__=='__main__':
    nets=topology.load_networks(); jobs=[(n,s,k) for n in nets if nets[n].max()<1000 for s in c.SYSTEMS for k in range(3)]
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(cell2,jobs))
    for part,use in (('all three networks',list(res)),('IEEE 118-bus only',[x for x in res if x[0][0].startswith('IEEE')]),('import graphs only',[x for x in res if not x[0][0].startswith('IEEE')])):
        print(part)
        for s in c.SYSTEMS:
            R=[r for j,r in use if j[1]==s]
            for k in R[0]: v=np.array([r[k][0] for r in R]); print(f'   {s:10s} {k:50s} median {np.median(v):.3g} failed {(~(v<1)).sum()}/{len(v)} warned {sum(r[k][1] for r in R)}')
