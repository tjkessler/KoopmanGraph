"""Prediction of the trap from the modes of the map, for the hall of cure.py. Steady crowd in a hall with a wall and a door, log density +-0.3 (two waves per side).
All fits assume a FLAT steady density, which is wrong. Modes come from the library's operator for this map.
library = DensityModel.fit; full = Gaussian likelihood of mode amplitudes; change = same, but only of their change."""
import math, sys, warnings, torch
from koopman_graph.density import *
warnings.simplefilter("ignore"); torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
L,D,tau=10.0,0.25,1.0; A,C=0.3,20; m=40; q=2*math.pi/L
wall=lambda x,y:(x>=5)&(x<5.5)&~((y>=4)&(y<6))
grid=DensityGrid([DensityAxis("x",C,0,L),DensityAxis("y",C,0,L)],blocked=lambda s:wall(s["x"],s["y"]))
free=~grid.evaluate(lambda s:1.0*wall(s["x"],s["y"])).flatten().bool()
Q=DensityModel([Diffusion("x",1.0),Diffusion("y",1.0)]).rate_matrix(grid); Q=(Q.to_dense() if Q.layout!=torch.strided else Q)[free][:,free]
r,V=torch.linalg.eigh(-(Q+Q.T)/2); r=r[1:]; V=V[:,1:]*math.sqrt(int(free.sum()))         # modes of the flat model on this map
g=torch.exp(torch.linspace(math.log(.02),math.log(2),1500)); lam=torch.exp(-g[:,None]*r*tau)

X=grid.evaluate(lambda s:s["x"]).flatten()[free]; Y=grid.evaluate(lambda s:s["y"]).flatten()[free]
Dc=0.286                                                          # what the fits see at this cell width (change-only fit, flat hall)
for A in (.03,.1,.3):
    w=torch.exp(A*(torch.cos(q*X)+torch.cos(q*Y))); w=w/w.mean(); a=(V*w[:,None]).mean(0)       # static pattern in the flat model's modes
    t=torch.exp(-Dc*r*tau); flick=-.5*((1-t**2)+(t-lam)**2).sum(1); miss=.5*((a*(1-lam))**2).sum(1)
    fit={N:round(g[(flick-N*miss).argmax()].item(),3) for N in (300,1000,3000,10000,30000,100000,1000000)}
    u=Dc*r*tau*t; pull=(a**2*(1-t)*u).sum(); noise=((u**2*(1-t**2)).sum())**.5
    print(f"pattern +-{A}: predicted fit {fit}; bias = noise at N* = {noise/pull:.0f} people")
