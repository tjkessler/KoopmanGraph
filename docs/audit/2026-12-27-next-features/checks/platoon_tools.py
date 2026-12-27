"""Adapt a shared rule to one drive from its first seconds: weighted pooling with source data."""
import sys, warnings, math, json
W=str(__import__('pathlib').Path(__file__).resolve().parents[4])
sys.path.insert(0,W+'/benchmarks/measured_networks')
import numpy as np, torch
from pathlib import Path
import platoons as P
from koopman_graph import GraphDMDBaseline
from koopman_graph.identification import graph_operator as G
warnings.simplefilter('ignore'); torch.set_num_threads(1)
D=Path(__import__('os').environ['PLATOONS'])  # folder with step2_ASta.csv and step2_ZalaZone.csv

class Weighted(GraphDMDBaseline):
    """The last `own` trajectories count fully, all earlier ones with weight w."""
    own=0; w=1.0; prior=None
    def _estimate_kinds(self, trajectories, regressions, constant, num_inputs):
        out=[]
        for pos in range(self._num_node_kinds):
            blocks=[]
            for group in (range(len(trajectories)-self.own,len(trajectories)), range(len(trajectories)-self.own)):
                parts=[]
                for k in group:
                    kind=self._kind_of_rows(trajectories[k],regressions[k]); parts.append(regressions[k].take(kind==pos))
                if parts:
                    d=torch.cat([p.design for p in parts]).double(); t=torch.cat([p.target for p in parts]).double()
                    m=torch.cat([p.movement() for p in parts]).double().square().sum(0)
                    blocks.append(G.RowBlock(d,t,m,len(d),constant))
                else: blocks.append(None)
            if blocks[1] is None: empty=G.RowBlock(blocks[0].design[:0],blocks[0].target[:0],0*blocks[0].movement,0,constant); blocks[1]=empty
            if blocks[0] is None: blocks[0]=G.RowBlock(blocks[1].design[:0],blocks[1].target[:0],0*blocks[1].movement,0,constant); self_w=1.0
            else: self_w=self.w
            if self.persist:
                p=blocks[0].design.shape[1]; K0=torch.zeros(blocks[0].target.shape[1],p,dtype=torch.float64)
                n=self.in_channels
                K0[:n,:n]=torch.eye(n)
                for j in range(1,self.delays): K0[j*n:(j+1)*n,(j-1)*n:j*n]=torch.eye(n)
                from dataclasses import replace
                blocks=[replace(b,target=b.target-b.design@K0.T) for b in blocks]
                out.append(blocks[0].solve_with(blocks[1],self_w,self.ridge)+K0)
            else: out.append(blocks[0].solve_with(blocks[1],self_w,self.ridge))
        return torch.stack(out),None
    persist=False

def fit(train,own,w,opts,persist=False):
    m=Weighted(adjacency='random_walk',time_step=P.STEP,node_kinds=True,**opts); m.own=len(own); m.w=w; m.persist=persist
    return m.fit([P.sequence(k) for k in train]+[P.sequence(k) for k in own])

def cut(p,a,b): return P.Platoon(p.cars,p.speed[a:b],p.gap[a:b],p.drive)
def err(model,test):
    f=P.forecasts(model,[P.sequence(k) for k in test],[P.starts(k) for k in test]); return P.losses(f,test)

if __name__=='__main__':
    parts=[q for item in P.read(D/'step2_ASta.csv') for q in P.stretches(item)]
    drives=sorted({p.drive for p in parts})
    for d in drives:
        ps=[p for p in parts if p.drive==d]; print(d,ps[0].cars,[len(p.speed)*P.STEP for p in ps],P.time_gaps(ps))
    for opts in ({'filter_degree':2,'delays':4,'ridge':1e-6},{'filter_degree':2,'delays':4,'ridge':1e-2},{'filter_degree':1,'delays':2,'ridge':1e-4}):
        print(opts)
        for persist in (False,True):
            tot={}
            for d in drives:
                test=[p for p in parts if p.drive==d]; order=test[0].cars
                train=[p for p in parts if p.cars!=order]
                base=err(fit(train,[],1.0,opts,persist),test)
                tot.setdefault('shared',{}).update(base)
            print('  persist' if persist else '  zero   ','shared', {d:np.round(P.total(tot['shared'],[d]),2).tolist() for d in drives},'all',np.round(P.total(tot['shared']),3))
