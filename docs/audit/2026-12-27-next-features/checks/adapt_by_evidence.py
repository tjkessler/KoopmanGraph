"""Weight of source data from the closed-form evidence of the first readings of the target (empirical Bayes)."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from platoon_tools import *
from concurrent.futures import ProcessPoolExecutor
GRID=np.logspace(-4,0,17)
which=sys.argv[1]; ridge=float(sys.argv[2]); hops=int(sys.argv[3]) if len(sys.argv)>3 else 2; OPT={'filter_degree':hops,'delays':4,'ridge':ridge}
def load():
    f='step2_ASta.csv' if which=='asta' else 'step2_ZalaZone.csv'
    return [q for item in P.read(D/f) for q in P.stretches(item)]
def longest(parts,d): return max((p for p in parts if p.drive==d),key=lambda p:len(p.speed))
def rows(platoons,opts):
    """followers' rows: design and measured targets"""
    m=GraphDMDBaseline(adjacency='random_walk',time_step=P.STEP,node_kinds=True,**opts)
    seqs=[P.sequence(k) for k in platoons]; m._read_labels(seqs); m.in_channels=2
    X,Y=[],[]
    for s in seqs:
        r,_=m._regression(s,None,0); k=m._kind_of_rows(s,r); r=r.take(k==0); X.append(r.design.double().numpy()); Y.append(r.target[:,:2].double().numpy())
    return np.concatenate(X),np.concatenate(Y)
def evidence(train,own,opts,thin=1.0):
    Xs,Ys=rows(train,opts); X,Y=rows(own,opts)
    p=X.shape[1]; n=len(X)
    sc=np.sqrt((Xs**2).mean(0)); sc[sc==0]=1; Xs=Xs/sc; X=X/sc
    Gs=Xs.T@Xs+ opts['ridge']*len(Xs)*np.eye(p); Ks=np.linalg.solve(Gs,Xs.T@Ys)
    R=Y-X@Ks; G=X.T@X; out=[]
    for w in GRID:
        A=w*Gs+G; dK=np.linalg.solve(A,X.T@R)
        quad=(R*R).sum(0)-(dK*(X.T@R)).sum(0)     # per channel
        logdet=np.linalg.slogdet(A)[1]-np.linalg.slogdet(w*Gs)[1]
        s2=quad/n
        # thin: readings in a row are not independent; count only a share of them
        out.append(-0.5*thin*n*np.log(s2).sum()-0.5*2*logdet)
    return np.array(out)
def job(a):
    d,held,n=a; parts=PARTS; t=longest(parts,d)
    train=[p for p in parts if (p.cars!=held if which=='asta' else 3<=len(p.cars)<=7)]
    own=[cut(t,0,n)]; test=[cut(t,n,len(t.speed))]
    e=evidence(train,own,OPT); w=float(GRID[int(e.argmax())])
    r={'w':w}
    r['unadapted']=P.total(err(fit(train,[],1.0,OPT),test)).tolist()
    r['pooled']=P.total(err(fit(train,own,1.0,OPT),test)).tolist()
    r['evidence']=P.total(err(fit(train,own,w,OPT),test)).tolist()
    for c in (0.03,0.1): r[f'fixed {c}']=P.total(err(fit(train,own,c,OPT),test)).tolist()
    r['own only']=P.total(err(fit(train,own,0.0,OPT),test)).tolist()
    return d,held,n,r
def init():
    global PARTS; PARTS=load()
if __name__=='__main__':
    init(); parts=PARTS; secs=(60,120,300) if which=='asta' else (60,120)
    jobs=[]
    for s in secs:
        n=int(s/P.STEP)
        for d in sorted({p.drive for p in parts if which=='asta' or len(p.cars)>=9}):
            t=longest(parts,d)
            if len(t.speed)>=n+P.LAGS+P.HORIZON+1: jobs.append((d,t.cars,n))
    with ProcessPoolExecutor(4,initializer=init) as ex: res=list(ex.map(job,jobs))
    for s in secs:
        R=[r for r in res if r[2]==int(s/P.STEP)]
        print(f'{which} ridge {ridge:g} burn-in {s}s, {len(R)} unseen drives'); 
        for name in ('unadapted','pooled','evidence','fixed 0.03','fixed 0.1','own only'):
            E=np.array([r[3][name] for r in R]); print(f'   {name:11s} rms last/all/gap {np.round(np.sqrt((E**2).mean(0)),2)}  last car per drive',np.round(E[:,0],2).tolist())
        print('   w by evidence',[f"{r[3]['w']:.2g}" for r in R],flush=True)
