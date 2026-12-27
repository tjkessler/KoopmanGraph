"""Can a user already control an unseen network through state_space? LQR with inputs at some nodes, and limits by clipping."""
import warnings; warnings.simplefilter('ignore')
import numpy as np, torch
from scipy.linalg import solve_discrete_are, expm
from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
rng=np.random.default_rng(0)
def graph(n):
    e={(int(rng.integers(0,i)),i) for i in range(1,n)}
    while len(e)<int(1.5*n):
        a,b=sorted(rng.integers(0,n,2).tolist())
        if a!=b: e.add((a,b))
    A=np.zeros((n,n))
    for a,b in e: A[a,b]=A[b,a]=1
    return A
def step(x,u,A,dt=0.1,sub=10):   # swing equation, u = power at the nodes
    for _ in range(sub):
        th,w=x[:,0],x[:,1]; f=np.stack([w,-0.1*w-(A*np.sin(th[:,None]-th[None])).sum(1)+u],1); x=x+dt/sub*f; x[:,0]+=0
    return x
seqs=[]
for _ in range(6):
    A=graph(20); x=rng.normal(0,.2,(20,2)); X,U=[x],[]
    for t in range(80): u=0.5*rng.normal(size=20); U.append(u); x=step(x,u,A); X.append(x)
    U.append(0*u); Y=np.stack(X)+0.002*rng.normal(size=(81,20,2)); i,j=np.nonzero(A)
    seqs.append(GraphSnapshotSequence.from_arrays(Y,np.stack([i,j]),control_inputs=np.stack(U)[...,None],dtype=torch.float64))
m=GraphDMDBaseline(time_step=0.1,adjacency='laplacian',filter_degree=2,dictionary='linear').fit(seqs)
for trial in range(3):
    A=graph(60); i,j=np.nonzero(A); g=GraphSnapshotSequence.from_arrays(np.zeros((1,60,2)),np.stack([i,j]),dtype=torch.float64)[0]
    ss=m.state_space(g); Ad,Bd,C,D=ss.to_numpy(); act=rng.choice(60,15,replace=False)
    names=list(range(120)); B=Bd[:,act]; Q=np.eye(120); R=0.1*np.eye(15); Pm=solve_discrete_are(Ad,B,Q,R); K=np.linalg.solve(R+B.T@Pm@B,B.T@Pm@Ad)
    x0=rng.normal(0,.3,(60,2)); out={}
    for name in ('no control','LQR from the fitted model','same, inputs limited to 0.3'):
        x=x0.copy(); cost=0
        for t in range(150):
            u=np.zeros(60)
            if name!='no control':
                q=-K@x.reshape(-1); u[act]=np.clip(q,-.3,.3) if 'limited' in name else q
            cost+=(x[:,1]**2).sum(); x=step(x,u,A)
        out[name]=round(float(cost),2)
    print('unseen 60-node grid, 15 nodes with input: squared frequency deviations over 15 s',out)
