"""Which reference should the growth check use? Systems that cool, warm, and really grow, fully recorded or with a silent hub.

today: growth of the model on its training graphs. recordings: growth of the readings around their mean.
smaller: the smaller of the two, so that every warning that either gives is kept.
"""
import warnings, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import expm
from growth_reference import observed
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.baselines.growth import grows_beyond_training as grows
def tree(n,rng,hub=0):
    A=np.zeros((n,n))
    for i in range(1,n): j=rng.integers(0,i) if i<4 else rng.integers(i-4,i); A[i,j]=A[j,i]=1
    for i in range(n//2):
        a,b=rng.integers(0,n,2)
        if a!=b: A[a,b]=A[b,a]=1
    for j in rng.choice(np.arange(1,n),hub,replace=False): A[0,j]=A[j,0]=1
    return A
def seq(A,X,silent=False):
    i,j=np.nonzero(A); m=None
    if silent: m=np.ones(X.shape[:2],bool); m[:,0]=False; X=X.copy(); X[:,0]=0
    return GraphSnapshotSequence.from_arrays(X,np.stack([i,j]),observation_masks=m,dtype=torch.float64)
KINDS={ # start, own rate, resting value
 'heat, random start':(lambda n,r:r.normal(size=n),0.0,0.0),'cooling from 1 to 0':(lambda n,r:1+.2*r.normal(size=n),-0.5,0.0),
 'warming from 0 to 1':(lambda n,r:.1*r.normal(size=n),-0.5,1.0),'growing, rate 0.5':(lambda n,r:r.normal(size=n),0.5,0.0),'growing, rate 1.5':(lambda n,r:1+.2*r.normal(size=n),1.5,0.0)}
def job(a):
    kind,seed,hub_train,hub_test,silent,delays,dic=a; warnings.simplefilter('ignore'); torch.set_num_threads(1); start,own,rest=KINDS[kind]; rng=np.random.default_rng([seed,hub_train,hub_test,silent]); dt=0.1
    def record(A,T):
        n=len(A); M=expm(dt*(own*np.eye(n)-(np.diag(A.sum(1))-A))); x=start(n,rng)-rest; X=[x]
        for _ in range(T): X.append(M@X[-1])
        X=np.stack(X)[...,None]+rest; return X,X+.01*X.std()*rng.normal(size=X.shape)
    tr=[]
    for _ in range(5): A=tree(40,rng,hub_train); tr.append(seq(A,record(A,30)[1],silent))
    A=tree(100,rng,hub_test); X,Y=record(A,20+delays-1); g=seq(A,Y)
    m=GraphDMDBaseline(adjacency='laplacian',time_step=dt,delays=delays,dictionary=dic).fit(tr)
    F=np.stack([q.x.numpy() for q in m.predict(g[delays-1],20,history=[g[i] for i in range(delays-1)] or None)]); V=X[delays:]; err=float(((F-V)**2).sum()/((V-V.mean())**2).sum())
    r=m.growth(g[0],steps=20); o=observed(tr); here,train=r.spectral_radius,r.training_spectral_radius
    return a,err,(grows(here,train,20),grows(here,o,20),grows(here,min(train,o),20))
if __name__=='__main__':
    jobs=[(k,s,h,t,q,d,dic) for k in KINDS for s in range(6) for h,t,q in ((0,0,False),(0,30,False),(25,30,False),(25,30,True)) for d,dic in ((1,'affine'),(2,'affine'),(1,'quadratic'))]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(job,jobs))
    tot=np.zeros((2,4),int)
    for k in KINDS:
        for h,t,q in ((0,0,False),(0,30,False),(25,30,False),(25,30,True)):
            v=[r for r in R if r[0][0]==k and r[0][2:5]==(h,t,q)]; bad=[r for r in v if not r[1]<1]; good=[r for r in v if r[1]<1]
            c=lambda x:[sum(r[2][i] for r in x) for i in range(3)]; tot[0]+=[len(bad),*c(bad)]; tot[1]+=[len(good),*c(good)]
            print(f"{k:22s} hub in training {h:2d}{' without sensor' if q else '':15s} hub in target {t:2d}: failed {len(bad):2d}, noticed today / recordings / smaller {c(bad)} | good {len(good):2d}, false alarms {c(good)}")
    print('all: failed, noticed today, recordings, smaller',tot[0].tolist(),'| good, false alarms',tot[1].tolist())
