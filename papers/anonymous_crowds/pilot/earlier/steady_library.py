"""Does more people help? Library fits of a diffusing crowd: steady vs. moving."""
import math, sys, warnings, torch
from koopman_graph.density import *
warnings.simplefilter("ignore")
L, D, tau, K = 10.0, 0.25, 1.0, int(sys.argv[1]) if len(sys.argv) > 1 else 1
grid = DensityGrid([DensityAxis("x", 20, 0, L), DensityAxis("y", 20, 0, L)])
def reflect(z): z = z % (2*L); return torch.where(z > L, 2*L - z, z)
def sim(n, seed, steady):
    g = torch.Generator().manual_seed(seed)
    z = L*torch.rand(n, 2, generator=g, dtype=torch.float64)
    if not steady: z = z*0.3
    path=[z]
    for _ in range(K):
        z = reflect(z + math.sqrt(2*D*tau)*torch.randn(n, 2, generator=g, dtype=torch.float64)); path.append(z)
    p=torch.stack(path); return {"x":p[...,0],"y":p[...,1]}
model=[Diffusion("x","D"),Diffusion("y","D")]
print("start      people   mean D   scatter   mean reported se   tracked se")
for steady in (True, False):
    for n in (100,1000,10000,100000):
        est, se = [], []
        for seed in range(24):
            rec = DensityRecording(grid.count(sim(n, seed, steady)), torch.arange(K+1)*tau, grid)
            r = DensityModel(model).fit(rec, initial={"D":D}).report
            est.append(r.coefficients["D"]); se.append(r.standard_errors["D"])
        e=torch.tensor(est); s=torch.tensor(se)
        print(f"{'steady' if steady else 'corner'} {n:9d}  {e.mean():.4f}  {e.std():.4f}    {s.median():.4f}      {D/math.sqrt(n*K):.4f}", flush=True)
