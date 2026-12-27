"""How sensitive is the growth of the recordings to scattered gaps? Stable heat on 40 nodes, so the true value is 1."""
from growth_reference_growing import *
def pairs(seqs):
    """growth measured on nodes that have a reading at both moments, instead of nodes without any gap"""
    best=1.0
    for s in seqs:
        x=torch.stack([q.x for q in s.snapshots]).double(); m=s.observation_masks; ok=torch.ones(x.shape[:2],dtype=bool) if m is None else m.reshape(len(x),-1); T=len(x); mid=x[ok].mean(0)
        for a in range(T):
            for b in range(a+max(1,T//4),T):
                k=ok[a]&ok[b]
                if k.sum()>1: best=max(best,float(((x[b,k]-mid).norm()/(x[a,k]-mid).norm())**(1/(b-a))))
    return best
if __name__=='__main__':
    for share in (0,.02,.1,.3):
        u,v=[],[]
        for seed in range(6):
            rng=np.random.default_rng(seed); A=tree(40,rng); M=expm(-.1*(np.diag(A.sum(1))-A)); x=rng.normal(size=40); X=[x]
            for _ in range(30): X.append(M@X[-1])
            X=np.stack(X)[...,None]; X=X+.01*X.std()*rng.normal(size=X.shape); m=rng.random(X.shape[:2])>=share; i,j=np.nonzero(A)
            s=[GraphSnapshotSequence.from_arrays(np.where(m[...,None],X,0),np.stack([i,j]),observation_masks=m,dtype=torch.float64)]; u.append(observed(s)); v.append(pairs(s))
        print(f'{100*share:.0f}% of readings missing: growth per step, only nodes without gaps {np.round(u,3).tolist()}, nodes measured at both moments {np.round(v,3).tolist()}')
