"""Fit one step or the whole forecast? Ridge weight chosen on drives held out of the training data, for both. Real platoons."""
import sys
from whole_horizon import *
RIDGES=(1e-6,1e-4,1e-2)
def split(parts,which,held):
    if which=='asta': return [p for p in parts if p.cars!=held],[p for p in parts if p.cars==held]
    tr=[p for p in parts if 3<=len(p.cars)<=7]; te=[p for p in parts if len(p.cars)>=9]
    if which=='strict': tr=[k for k in tr if not any(P.later_part(k.cars,w.cars) for w in te)]
    return tr,te
def job(a):
    which,held,fold,ridge=a; torch.set_num_threads(1); parts=load('asta' if which=='asta' else 'zala'); tr,te=split(parts,which,held)
    if fold is not None:   # score on held-out drives of the training data
        ds=sorted({p.drive for p in tr}); out=set(ds[fold::3]); te=[p for p in tr if p.drive in out]; tr=[p for p in tr if p.drive not in out]
    K,sc=ls(tr,ridge,False); one=score(K,te,False); whole=score(multistep(tr,K,sc,False,stride=20 if which=='asta' else 40),te,False); return a,one,whole
if __name__=='__main__':
    cases=[('asta',o) for o in sorted({p.cars for p in load('asta')})]+[('zala',0),('strict',0)]
    jobs=[(w,h,f,r) for w,h in cases for f in (None,0,1,2) for r in RIDGES]
    with ProcessPoolExecutor(4) as ex: R={a:(o,w) for a,o,w in ex.map(job,jobs)}
    rng=np.random.default_rng(0)
    for name in ('asta','zala','strict'):
        final={k:{} for k in ('one step','whole forecast','chosen of the two')}; notes=[]
        for w,h in cases:
            if w!=name: continue
            cv=np.array([[np.sqrt(np.mean([P.total(R[(w,h,f,r)][m])[1]**2 for f in range(3)])) for r in RIDGES] for m in (0,1)])
            i,j=int(cv[0].argmin()),int(cv[1].argmin()); final['one step'].update(R[(w,h,None,RIDGES[i])][0]); final['whole forecast'].update(R[(w,h,None,RIDGES[j])][1]); final['chosen of the two'].update(R[(w,h,None,RIDGES[i])][0] if cv[0].min()<=cv[1].min() else R[(w,h,None,RIDGES[j])][1]); notes.append((h,'ridge',RIDGES[i],RIDGES[j],'held-out error %.3f %.3f'%(cv[0].min(),cv[1].min())))
        ds=sorted(final['one step']); print(name,len(ds),'drives',notes)
        for k,t in final.items():
            rest=[d for d in ds if not(name=='asta' and d==2)]; f=lambda i:100*(P.total(t,i)[1]/P.total(final['one step'],i)[1]-1)
            b=[f(rng.choice(ds,len(ds)).tolist()) for _ in range(2000)]
            print(f"   {k:18s} last car {P.total(t,ds)[0]:.2f} all cars {P.total(t,ds)[1]:.2f} m/s | all cars against one step {f(ds):+.0f}% ({np.percentile(b,2.5):+.0f} to {np.percentile(b,97.5):+.0f}), without the unusual drive {f(rest):+.0f}%, better on {sum(t[d][1,0]<final['one step'][d][1,0] for d in ds)}/{len(ds)}")
