"""One-step least squares against a fit of the whole forecast (simulation error), and pairwise products."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from platoon_tools import *
from concurrent.futures import ProcessPoolExecutor
L=4; H=P.HORIZON
def load(which):
    f='step2_ASta.csv' if which=='asta' else 'step2_ZalaZone.csv'
    return [q for item in P.read(D/f) for q in P.stretches(item)]
def windows(platoons,stride):
    """list of (x: windows,time L+H,cars,2) by number of cars"""
    out={}
    for p in platoons:
        g=np.column_stack([np.zeros(len(p.gap)),p.gap]); x=np.stack([g,p.speed],-1)
        for s in range(0,len(x)-L-H+1,stride): out.setdefault(x.shape[1],[]).append(x[s:s+L+H])
    return [torch.tensor(np.stack(v)) for v in out.values()]
LIM=None
def feats(win,pair):
    """win: W,L,C,2 newest last -> followers' features W,C-1,p"""
    W,_,C,_=win.shape
    psi=torch.cat([win.flip(1).permute(0,2,1,3).reshape(W,C,2*L),torch.ones(W,C,1,dtype=win.dtype)],-1)
    z=torch.zeros_like(psi[:,:1])
    one=torch.cat([z,psi[:,:-1]],1); two=torch.cat([z,z,psi[:,:-2]],1)[:,:C]
    f=torch.cat([psi,one,two],-1)[:,1:]
    if pair:
        g,v=(win[:,-1,1:,0]-20)/10,(win[:,-1,1:,1]-20)/10; u=(win[:,-1,:-1,1]-20)/10
        if LIM is not None: g,v,u=(a.clamp(*b) for a,b in zip((g,v,u),LIM))
        q=torch.stack([g*g,g*v,g*u,v*v,v*u,u*u],-1)
        if pair=='gap': tg=(win[:,-1,1:,0]/win[:,-1,1:,1].clamp_min(3)); q=torch.cat([q,torch.stack([1/tg.clamp_min(.3)],-1)],-1)
        f=torch.cat([f,q],-1)
    return f
def rollout(K,w,pair,steps=H):
    win=w[:,:L]; out=[]
    for k in range(steps):
        y=feats(win,pair)@K.T
        nxt=torch.cat([w[:,L+k,:1],y],1) # true leader
        out.append(y); win=torch.cat([win[:,1:],nxt[:,None]],1)
    return torch.stack(out,1)
def ls(train,ridge,pair):
    X,Y=[],[]
    for p in train:
        g=np.column_stack([np.zeros(len(p.gap)),p.gap]); x=torch.tensor(np.stack([g,p.speed],-1))
        win=x.unfold(0,L,1).permute(0,3,1,2)[:-1]; f=feats(win,pair); X.append(f.reshape(-1,f.shape[-1])); Y.append(x[L:,1:].reshape(-1,2))
    X,Y=torch.cat(X),torch.cat(Y); n=len(X); 
    const=[2*L,4*L+1,6*L+2]
    mx,my=X.mean(0),Y.mean(0); mx[const[1:]]=0  # keep hop constants penalised like others, own constant free
    mx[const[0]]=0; Xc=X-mx; Yc=Y-my; Xc[:,const[0]]=0
    sc=Xc.square().mean(0).sqrt(); sc[sc==0]=1; A=Xc/sc
    K=torch.linalg.solve(A.T@A+ridge*n*torch.eye(A.shape[1],dtype=A.dtype),A.T@Yc)/sc[:,None]
    K=K.T.clone(); K[:,const[0]]=my-K@mx
    return K,sc
def multistep(train,K0,sc,pair,lam=1e-4,iters=60,stride=20):
    ws=windows(train,stride); sd=torch.tensor([10.0,2.0],dtype=torch.float64)
    M=torch.zeros_like(K0).requires_grad_(True)     # change in scaled coordinates
    opt=torch.optim.LBFGS([M],max_iter=iters,history_size=20,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); K=K0+M/sc; tot=0; n=0
        for w in ws:
            e=(rollout(K,w,pair)-w[:,L:,1:])/sd; tot=tot+e.square().sum(); n+=e.numel()
        l=tot/n+lam*M.square().sum(); l.backward(); return l
    opt.step(loss); return (K0+M/sc).detach()
def score(K,test,pair):
    """same starting points and measures as the benchmark"""
    pred=[]
    for p in test:
        g=np.column_stack([np.zeros(len(p.gap)),p.gap]); x=torch.tensor(np.stack([g,p.speed],-1))
        w=torch.stack([x[s-L+1:s+1+H] for s in P.starts(p)]); pred.append(rollout(K,w,pair).numpy())
    return P.losses(pred,test)
def job(a):
    which,held,ridge,pair=a; torch.set_num_threads(1); parts=load(which)
    if which=='asta': test=[p for p in parts if p.cars==held]; train=[p for p in parts if p.cars!=held]
    else: train=[p for p in parts if 3<=len(p.cars)<=7]; test=[p for p in parts if len(p.cars)>=9]
    global LIM
    G=(np.concatenate([p.gap.ravel() for p in train])-20)/10; V=(np.concatenate([p.speed.ravel() for p in train])-20)/10
    LIM=None; K,sc=ls(train,ridge,pair); a1=score(K,test,pair)
    lo=[tuple(np.quantile(z,[.005,.995])) for z in (G,V,V)]; LIM=lo
    K,sc=ls(train,ridge,pair); a2=score(K,test,pair)
    return which,held,ridge,pair,a1,a2
if __name__=='__main__':
    parts=load('asta'); orders=sorted({p.cars for p in parts})
    jobs=[('asta',o,r,q) for q in (False,True) for r in (1e-6,1e-4,1e-2) for o in orders]
    if len(sys.argv)>1: jobs=[('zala',0,r,q) for q in (False,True) for r in (1e-6,1e-4,1e-2)]
    with ProcessPoolExecutor(3) as ex: res=list(ex.map(job,jobs))
    for q in (False,True,'gap'):
        for r in (1e-6,1e-4,1e-2):
            R=[x for x in res if x[2]==r and x[3]==q]
            if not R: continue
            for nm,k in (('unlimited',4),('limited  ',5)):
                t={}; [t.update(x[k]) for x in R]
                print(f'pair={q!s:5} ridge {r:g} {nm} last/all/gap {np.round(P.total(t),2)} per order last car',[round(float(P.total(x[k])[0]),2) for x in R], 'outlier drive' ,round(float(P.total(t,[2])[0]),2) if jobs[0][0]=='asta' else '',flush=True)
