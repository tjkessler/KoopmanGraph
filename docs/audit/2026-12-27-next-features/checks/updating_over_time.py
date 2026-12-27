"""PEMS07 (98 days, 150 sensors): does refitting over time help, and which part: the seasonal profile or the operator?"""
import numpy as np
X=np.load('data/pems07/raw/PEMS07.npz')['data'][...,0].astype(float); rng=np.random.default_rng(0); X=X[:,rng.choice(X.shape[1],150,replace=False)]
W=7*288; L=12; H=12
def prof(Y,start):  # weekly mean per sensor
    out=np.zeros((W,Y.shape[1])); 
    for k in range(W): out[k]=Y[(k-start)%W::W].mean(0)
    return out
def fit(R):   # shared autoregression with 12 lags on deviations; R T,N
    A=np.stack([R[L-1-j:len(R)-1-j] for j in range(L)],-1).reshape(-1,L); b=R[L:].reshape(-1); return np.linalg.solve(A.T@A+1e-6*len(A)*np.eye(L)*A.var(),A.T@b)
def mae(P,K,a,b):
    t=np.arange(a,b-H,3); D=X-P[np.arange(len(X))%W]; win=np.stack([D[t-j] for j in range(L)],-1); e=[]
    for h in range(1,H+1):
        y=win@K; e.append(abs(y+P[(t+h)%W]-X[t+h]).mean()); win=np.concatenate([y[...,None],win[...,:-1]],-1)
    return np.mean(e)
res={k:[] for k in ('static','operator refitted','profile refitted','both refitted, last 4 weeks','both refitted, all past')}
P0=prof(X[:4*W],0); K0=fit(X[:4*W]-P0[np.arange(4*W)%W])
for w in range(4,14):
    a,b=w*W,min((w+1)*W,len(X)); 
    if b-a<288: break
    last=X[a-4*W:a]; P1=prof(last,(a-4*W)%W); D0=last-P0[np.arange(a-4*W,a)%W]; D1=last-P1[np.arange(a-4*W,a)%W]
    Pa=prof(X[:a],0)
    res['static'].append(mae(P0,K0,a,b)); res['operator refitted'].append(mae(P0,fit(D0),a,b)); res['profile refitted'].append(mae(P1,K0,a,b)); res['both refitted, last 4 weeks'].append(mae(P1,fit(D1),a,b)); res['both refitted, all past'].append(mae(Pa,fit(X[:a]-Pa[np.arange(a)%W]),a,b))
for k,v in res.items(): print(f'{k:32s} mean {np.mean(v):.2f}  by week',np.round(v,1).tolist())
