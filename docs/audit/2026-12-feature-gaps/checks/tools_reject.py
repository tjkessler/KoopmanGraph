# ruff: noqa
import warnings; warnings.filterwarnings("ignore")
import torch, traceback
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import MultiTrajectory
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark as S
import koopman_graph, koopman_graph.analysis as A
tr=[S.generate(num_nodes=12,num_timesteps=20,topology="ring",seed=s) for s in range(12)]
m=GraphDMDBaseline(time_step=.1).fit(MultiTrajectory(tr[:3])); h=tr[5]
print("top level export:",hasattr(koopman_graph,"GraphDMDBaseline")); print(m)
from koopman_graph.uq import ConformalKoopmanUQ
from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.export import export_inference_module
def t(n,f):
    try: r=f(); print("OK  ",n,type(r).__name__)
    except Exception as e: print("FAIL",n,type(e).__name__,str(e)[:110])
t("spectral_residuals",lambda:A.spectral_residuals(m,h))
t("decode_mode_shapes",lambda:A.decode_mode_shapes(m,h[0]))
t("resdmd",lambda:A.resdmd(m,h))
t("koopman_spectral_clustering",lambda:A.koopman_spectral_clustering(m,h[0].edge_index,2))
t("graph_dispersion",lambda:A.graph_dispersion(m.operator))
t("conformal",lambda:ConformalKoopmanUQ(m).calibrate(MultiTrajectory(tr[:10]),steps=3))
t("observer",lambda:KoopmanObserver(m).filter(h))
t("export",lambda:export_inference_module(m,h[0]))
t("model.save",lambda:m.save("/tmp/x"))
import inspect
for f in (A.spectral_residuals,A.decode_mode_shapes,A.resdmd,ConformalKoopmanUQ.calibrate,KoopmanObserver.__init__,KoopmanObserver.filter): print(f.__qualname__,inspect.signature(f))
