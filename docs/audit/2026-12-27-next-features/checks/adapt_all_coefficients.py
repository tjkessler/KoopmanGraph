"""Adaptation against simpler rivals on both data sets, any weight, with bootstrap over drives."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from whole_horizon import *   # own implementation, checked against the library
from concurrent.futures import ProcessPoolExecutor
def XY(platoons):
    X,Y,C=[],[],[]
    for p in platoons:
        g=np.column_stack([np.zeros(len(p.gap)),p.gap]); x=torch.tensor(np.stack([g,p.speed],-1))
        win=x.unfold(0,L,1).permute(0,3,1,2)[:-1]; f=feats(win,False)
        X.append(f.reshape(-1,f.shape[-1])); Y.append(x[L:,1:].reshape(-1,2)); C.append(torch.arange(f.shape[1]).repeat(len(f)))
    return torch.cat(X),torch.cat(Y),torch.cat(C)
def solve(X,Y,w,ridge,sc):
    A=X/sc; W=w[:,None]; P0=torch.eye(A.shape[1],dtype=A.dtype)*ridge*w.sum(); P0[2*L,2*L]=0
    return (torch.linalg.solve(A.T@(W*A)+P0,A.T@(W*Y))/sc[:,None]).T
class Off:  # rollout with an offset per car
    def __init__(s,K,b): s.K,s.b=K,b
def score2(K,test,b=None):
    pred=[]
    for p in test:
        g=np.column_stack([np.zeros(len(p.gap)),p.gap]); x=torch.tensor(np.stack([g,p.speed],-1))
        w=torch.stack([x[s-L+1:s+1+H] for s in P.starts(p)]); win=w[:,:L]; out=[]
        for k in range(H):
            y=feats(win,False)@K.T
            if b is not None: y=y+b
            out.append(y); win=torch.cat([win[:,1:],torch.cat([w[:,L+k,:1],y],1)[:,None]],1)
        pred.append(torch.stack(out,1).numpy())
    return P.total(P.losses(pred,test))
def job(a):
    which,d,held,n,ridge=a; torch.set_num_threads(1); parts=PARTS[which]
    t=max((p for p in parts if p.drive==d),key=lambda p:len(p.speed))
    train=[p for p in parts if (p.cars!=held if which=='asta' else 3<=len(p.cars)<=7)]
    own=cut(t,0,n); test=[cut(t,n,len(t.speed))]
    X,Y,_=XY(train); Xo,Yo,Co=XY([own]); sc=((X-X.mean(0)).square().mean(0).sqrt()); sc[sc<1e-9]=1
    r={'minutes':sum(len(p.speed) for p in train)*P.STEP/60}
    one=torch.ones
    K=solve(X,Y,one(len(X),dtype=X.dtype),ridge,sc); r['unadapted']=score2(K,test).tolist()
    res=Yo-Xo@K.T; r['offset shared']=score2(K,test,res.mean(0)).tolist()
    r['offset per car']=score2(K,test,torch.stack([res[Co==c].mean(0) for c in range(int(Co.max())+1)])).tolist()
    XX,YY=torch.cat([X,Xo]),torch.cat([Y,Yo])
    for w in (0.003,0.01,0.03,0.1,0.3,1.0):
        ww=torch.cat([torch.full((len(X),),w,dtype=X.dtype),one(len(Xo),dtype=X.dtype)]); r[f'w={w:g}']=score2(solve(XX,YY,ww,ridge,sc),test).tolist()
    # source counts as much as c times the new recording
    for c in (1,3,10):
        w=min(1.0,c*len(Xo)/len(X)); ww=torch.cat([torch.full((len(X),),w,dtype=X.dtype),one(len(Xo),dtype=X.dtype)]); r[f'source={c}x']=score2(solve(XX,YY,ww,ridge,sc),test).tolist()
    r['own only']=score2(solve(Xo,Yo,one(len(Xo),dtype=X.dtype),ridge,sc),test).tolist()
    return which,d,n,r
def init():
    global PARTS; PARTS={w:load(w) for w in ('asta','zala')}
if __name__=='__main__':
    init(); jobs=[]
    for ridge in (1e-6,1e-4,1e-2):
      for which in ('asta','zala'):
        for s in (60,120,300):
            n=int(s/P.STEP)
            for d in sorted({p.drive for p in PARTS[which] if which=='asta' or len(p.cars)>=9}):
                t=max((p for p in PARTS[which] if p.drive==d),key=lambda p:len(p.speed))
                if len(t.speed)>=n+P.LAGS+P.HORIZON+1: jobs.append((which,d,t.cars,n,ridge))
    with ProcessPoolExecutor(4,initializer=init) as ex: res=list(ex.map(job,jobs))
    rng=np.random.default_rng(0)
    for ridge in (1e-6,1e-4,1e-2):
      for which in ('asta','zala'):
        for s in (60,120,300):
            R=[r[3] for j,r in zip(jobs,res) if j[0]==which and j[3]==int(s/P.STEP) and j[4]==ridge]; ds=[j[1] for j in jobs if j[0]==which and j[3]==int(s/P.STEP) and j[4]==ridge]
            if len(R)<4: continue
            print(f'\n{which} ridge {ridge:g} burn-in {s}s, {len(R)} drives, source {np.mean([r["minutes"] for r in R]):.0f} min')
            B=np.array([r['unadapted'] for r in R]); rm=lambda x:np.sqrt((x**2).mean(0))
            for k in R[0]:
                if k=='minutes': continue
                E=np.array([r[k] for r in R]); g=100*(1-rm(E)/rm(B)); 
                bs=[]
                for _ in range(2000):
                    i=rng.integers(0,len(R),len(R)); bs.append(100*(1-rm(E[i])[1]/rm(B[i])[1]))
                rest=[i for i,d in enumerate(ds) if not(which=='asta' and d==2)]
                g2=100*(1-rm(E[rest])/rm(B[rest]))
                print(f'  {k:15s} last {rm(E)[0]:5.2f} all {rm(E)[1]:5.2f} gap {rm(E)[2]:5.2f} | gain all cars {g[1]:6.1f}% ({np.percentile(bs,2.5):.0f} to {np.percentile(bs,97.5):.0f}), without outlier {g2[1]:6.1f}% | better on {(E[:,1]<B[:,1]).sum()}/{len(R)} worst ratio {np.max(E[:,1]/B[:,1]):.2f}',flush=True)
