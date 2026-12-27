"""If a settings search may choose levels of nodes (SeasonalProfile) on held-out training drives, does it gain? Public classes."""
from node_levels_library import *
def errors(train,test,opts,levels,n):
    seqs=[P.sequence(p) for p in train]; tseq=[P.sequence(p) for p in test]; at=[range(n+3,len(p.speed)-P.HORIZON,P.HORIZON) for p in test]
    if levels: seqs=[SeasonalProfile.fit(s).transform_sequence(s) for s in seqs]; tseq=[SeasonalProfile.fit(s.slice(0,n)).transform_sequence(s) for s in tseq]
    m=GraphDMDBaseline(**opts).fit(seqs); out={}
    for p,f,s,b in zip(test,P.forecasts(m,tseq,at),tseq,at): out[p.drive]=float(((f-np.stack([np.stack([s[k+h].x[1:].numpy() for h in range(1,P.HORIZON+1)]) for k in b]))[...,1]**2).mean())
    return out
def longest(ps,n):
    best={}
    for p in ps:
        if p.drive not in best or len(p.speed)>len(best[p.drive].speed): best[p.drive]=p
    return [p for p in best.values() if len(p.speed)>=n+P.LAGS+P.HORIZON+1]
def job2(a):
    which,order,n=a; parts=[q for item in P.read(D/('step2_ASta.csv' if which=='asta' else 'step2_ZalaZone.csv')) for q in P.stretches(item)]
    train=[p for p in parts if p.cars!=order] if which=='asta' else [p for p in parts if 3<=len(p.cars)<=7]; test=longest([p for p in parts if p.cars==order] if which=='asta' else [p for p in parts if len(p.cars)>=9],n)
    if which=='strict': train=[k for k in train if not any(P.later_part(k.cars,w.cars) for w in test)]
    ds=sorted({p.drive for p in train}); score={}
    for ridge in (1e-6,1e-4,1e-2):
        o=dict(adjacency='random_walk',time_step=P.STEP,node_kinds=True,filter_degree=2,delays=4,ridge=ridge)
        for lev in (False,True):
            e=[]
            for f in range(3): out=set(ds[f::3]); e+=list(errors([p for p in train if p.drive not in out],longest([p for p in train if p.drive in out],n),o,lev,n).values())
            score[(ridge,lev)]=np.sqrt(np.mean(e))
    pick=lambda allow:min((k for k in score if allow or not k[1]),key=score.get); r={}
    for name,k in (('without the option',pick(False)),('with the option',pick(True))): r[name]=(k,errors(train,test,dict(adjacency='random_walk',time_step=P.STEP,node_kinds=True,filter_degree=2,delays=4,ridge=k[0]),k[1],n))
    return a,r,{k:round(float(v),3) for k,v in score.items()}
if __name__=='__main__':
    orders=sorted({p.cars for item in P.read(D/'step2_ASta.csv') for p in P.stretches(item)})
    with ProcessPoolExecutor(3) as ex: R=list(ex.map(job2,[('asta',o,120) for o in orders]+[('zala',0,120),('strict',0,120)]))
    for name in ('asta','zala','strict'):
        t={k:{} for k in ('without the option','with the option')}
        for a,r,s in R:
            if a[0]==name:
                for k in t: t[k].update(r[k][1])
                print(name,a[1] or '',{k:v[0] for k,v in r.items()},'held-out errors',s)
        x,y=(np.sqrt(np.mean(list(t[k].values()))) for k in t); print(f'   {name}: error of all cars {x:.2f} without and {y:.2f} m/s with the option ({100*(y/x-1):+.0f}%)',flush=True)
