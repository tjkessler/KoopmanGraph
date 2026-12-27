"""Levels of nodes with the public classes of version 0.21.0: SeasonalProfile without a period, then GraphDMDBaseline."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from platoon_tools import *
from concurrent.futures import ProcessPoolExecutor
from koopman_graph.data import SeasonalProfile
def job(a):
    which,ridge,n=a; parts=[q for item in P.read(D/('step2_ASta.csv' if which=='asta' else 'step2_ZalaZone.csv')) for q in P.stretches(item)]
    opts=dict(adjacency='random_walk',time_step=P.STEP,node_kinds=True,filter_degree=2,delays=4,ridge=ridge); out={k:{} for k in ('today','levels')}
    groups=[(o,[p for p in parts if p.cars!=o],[p for p in parts if p.cars==o]) for o in sorted({p.cars for p in parts})] if which=='asta' else [(0,[p for p in parts if 3<=len(p.cars)<=7],[p for p in parts if len(p.cars)>=9])]
    for _,train,test in groups:
        if which=='strict': train=[k for k in train if not any(P.later_part(k.cars,w.cars) for w in test)]
        best={}
        for p in test:
            if len(p.speed)>len(best.get(p.drive,p).speed)-1: best[p.drive]=p
        test=[p for p in best.values() if len(p.speed)>=n+P.LAGS+P.HORIZON+1]
        seqs=[P.sequence(p) for p in train]; tseq=[P.sequence(p) for p in test]; at=[range(n+3,len(p.speed)-P.HORIZON,P.HORIZON) for p in test]
        m=GraphDMDBaseline(**opts).fit(seqs); lev=GraphDMDBaseline(**opts).fit([SeasonalProfile.fit(s).transform_sequence(s) for s in seqs])
        moved=[SeasonalProfile.fit(s.slice(0,n)).transform_sequence(s) for s in tseq]
        for name,model,data in (('today',m,tseq),('levels',lev,moved)):
            for p,f,s,b in zip(test,P.forecasts(model,data,at),data,at):
                truth=np.stack([np.stack([s[k+h].x[1:].numpy() for h in range(1,P.HORIZON+1)]) for k in b]); out[name][p.drive]=float(((f-truth)[...,1]**2).mean())
    return a,out
if __name__=='__main__':
    jobs=[(w,r,120) for w in ('asta','zala','strict') for r in (1e-6,1e-4,1e-2)]
    with ProcessPoolExecutor(3) as ex:
        for (w,r,n),o in ex.map(job,jobs):
            ds=sorted(o['today']); a,b=(np.array([o[k][d] for d in ds]) for k in ('today','levels')); print(f'{w} ridge {r:g}, levels from the first {n//2} s, {len(ds)} drives: speed error of all cars {np.sqrt(a.mean()):.2f} -> {np.sqrt(b.mean()):.2f} m/s ({100*(np.sqrt(b.mean()/a.mean())-1):+.0f}%), better on {(b<a).sum()}',flush=True)
