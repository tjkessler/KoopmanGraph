"""Walkers with a hidden heading in a steady crowd: what do two or three snapshots tell about speed and wander?"""
import torch, math
from design import *
n,H,L=10,8,5.0
g=DensityGrid([DensityAxis("x",n,0,L),DensityAxis("y",n,0,L),DensityAxis.angle("heading",H)])
T=[Drift("x","speed",lambda s:torch.cos(s["heading"])),Drift("y","speed",lambda s:torch.sin(s["heading"])),Diffusion("heading","wander")]
c={"speed":1.0,"wander":0.5}; S=n*n*H
O=torch.kron(torch.eye(n*n),torch.ones(H,1))
Q=DensityModel(T,coefficients=c).rate_matrix(g); Q=Q.to_dense() if Q.layout!=torch.strided else Q
Q=Q if Q.sum(1).abs().max()<1e-9 else Q.T
w=torch.linalg.lstsq(torch.cat([Q.T,torch.ones(1,S)]),torch.cat([torch.zeros(S),torch.ones(1)])[:,None]).solution[:,0].clamp_min(0); w/=w.sum()
print("steady density, max/min over places:", round(((w@O).max()/(w@O).min()).item(),2))
corner=torch.zeros(n,n,H); corner[:4,:4]=1; corner=(corner/corner.sum()).flatten()
for tau in (0.5,1.0):
    P=torch.matrix_exp(Q*tau); po=w@O; J=O.T@(w[:,None]*P)@O; relink=(J**2/po[:,None]/po[None]).sum()
    print(f"tau={tau}: N x relink = sum of squared singular values = {relink:.1f}")
    for k in (1,2):
        F,K=info(T,c,[g]*k,tau,w,O,["speed","wander"]); F2,_=info(T,c,[g]*k,tau,corner,O,["speed","wander"])
        sd=lambda A:[round(v,3) for v in torch.linalg.inv(A).diagonal().sqrt().tolist()]
        print(f"  {k+1} snapshots  steady crowd of any size: relative sd (speed,wander) {sd(K)}   crowd starting in a corner, 10,000 people: {sd(F2*1e4)}   flow info of steady start: {F.abs().max():.1e}")
