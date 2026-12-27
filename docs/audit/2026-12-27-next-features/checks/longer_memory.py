"""Does a longer memory replace constants of the nodes? Same test points for all models. n = first readings used."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import whole_horizon as M
from whole_horizon import *
from concurrent.futures import ProcessPoolExecutor
def arr(p): return torch.tensor(np.stack([np.column_stack([np.zeros(len(p.gap)),p.gap]),p.speed],-1))
def rows(p,L):
    M.L=L; x=arr(p); win=x.unfold(0,L,1).permute(0,3,1,2)[:-1]; f=M.feats(win,False); return f,x[L:,1:]
def run(x,K,L,begin,b=None):
    M.L=L; w=torch.stack([x[s-L+1:s+1+H] for s in begin]); win=w[:,:L]; out=[]
    for k in range(H):
        y=M.feats(win,False)@K.T
        if b is not None: y=y+b
        out.append(y); win=torch.cat([win[:,1:],torch.cat([w[:,L+k,:1],y],1)[:,None]],1)
    e=(torch.stack(out,1)-w[:,L:,1:])[...,1]; return [float(e[:,:,-1].square().mean()),float(e.square().mean())]
def fitK(train,L,ridge,own):
    X,Y=[],[]
    for p in train:
        f,y=rows(p,L)
        if own: f=f-f.mean(0); y=y-y.mean(0)
        X.append(f.reshape(-1,f.shape[-1])); Y.append(y.reshape(-1,2))
    X,Y=torch.cat(X),torch.cat(Y); c=2*L; mx,my=X.mean(0),Y.mean(0); mx=mx.clone(); mx[[4*L+1,6*L+2]]=0; mx[c]=0
    A=X-mx; B=Y-my; A[:,c]=0; sc=A.square().mean(0).sqrt(); sc[sc<1e-9]=1; A=A/sc; q=torch.eye(A.shape[1],dtype=A.dtype)*ridge*len(A); q[c,c]=1
    K=(torch.linalg.solve(A.T@A+q,A.T@B)/sc[:,None]).T; K[:,c]=0
    XX=torch.cat([rows(p,L)[0].reshape(-1,X.shape[1]) for p in train]); YY=torch.cat([rows(p,L)[1].reshape(-1,2) for p in train]); K[:,c]=(YY-XX@K.T).mean(0); return K
def job(a):
    which,d,held,n,ridge=a; torch.set_num_threads(1); parts=PARTS[which]
    t=max((p for p in parts if p.drive==d),key=lambda p:len(p.speed)); train=[p for p in parts if (p.cars!=held if which=='asta' else 3<=len(p.cars)<=7)]
    x=arr(t); begin=list(range(n+3,len(x)-H,H)); r={}
    for L in (4,8,16):
        for own in (False,True):
            K=fitK(train,L,ridge,own); f,y=rows(cut(t,0,n),L); b=(y-f@K.T).mean(0)
            if not own: r[f'delays {L}, one constant']=run(x,K,L,begin)
            r[f'delays {L}, own constants in '+('training and target' if own else 'target only')]=run(x,K,L,begin,b)
    return r
def init():
    global PARTS; PARTS={w:load(w) for w in ('asta','zala')}
if __name__=='__main__':
    init()
    for ridge in (1e-6,1e-4,1e-2):
      for which in ('asta','zala'):
        for s in (30,60,120):
            n=int(s/P.STEP); jobs=[]
            for d in sorted({p.drive for p in PARTS[which] if which=='asta' or len(p.cars)>=9}):
                t=max((p for p in PARTS[which] if p.drive==d),key=lambda p:len(p.speed))
                if len(t.speed)>=n+4+H+1: jobs.append((which,d,t.cars,n,ridge))
            with ProcessPoolExecutor(4,initializer=init) as ex: R=list(ex.map(job,jobs))
            B=np.array([r['delays 4, one constant'] for r in R]); print(f'{which} ridge {ridge:g} first {s}s, {len(R)} drives')
            for k in R[0]:
                E=np.array([r[k] for r in R]); print(f'   {k:50s} last car {np.sqrt(E[:,0].mean()):.2f} all {np.sqrt(E[:,1].mean()):.2f} better {(E[:,1]<B[:,1]).sum()}/{len(R)} worst ratio {np.sqrt((E[:,1]/B[:,1]).max()):.2f}',flush=True)
