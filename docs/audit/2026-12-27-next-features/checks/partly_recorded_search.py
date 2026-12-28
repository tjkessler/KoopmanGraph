"""Settings that select_graph_dmd finds when only parts of a network were recorded.

The search sees six recorded parts of 64 nodes, with their unrecorded neighbors as nodes without
readings. The chosen model then forecasts the whole network over 20 steps from new states. Errors are
squared and relative to the variance. Run it with PYTHONPATH set to the src folder of the version to test.
"""
import sys, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'benchmarks/size_transfer'))
import common as c, topology, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from koopman_graph.baselines import GraphRateBaseline, select_graph_dmd
from koopman_graph.data import GraphSnapshotSequence


def network(name):
    if name in ('mesh', 'hubs-2.5'): return c.make_graph(name, 300, 1)
    return topology.load_networks()[name]


def sequence(values, edges, mask=None):
    return GraphSnapshotSequence.from_arrays(values, torch.tensor(edges), observation_masks=mask, dtype=torch.float64)


def marked(edges, nodes, values):
    """The recorded nodes and their neighbors without readings, for versions that have no part()."""
    size = values.shape[1]; inside = np.zeros(size, bool); inside[nodes] = True
    around = np.setdiff1d(edges[1][inside[edges[0]]], nodes); every = np.r_[nodes, around].astype(int)
    place = np.full(size, -1); place[every] = np.arange(len(every)); links = place[edges]
    x = values[:, every].copy(); x[:, len(nodes):] = x[:, :len(nodes)].mean(axis=1, keepdims=True)
    return sequence(x, links[:, (links >= 0).all(axis=0)], np.tile(np.arange(len(every)) < len(nodes), (len(x), 1)))


def cell(job):
    name, system, stride, seed = job; warnings.simplefilter('ignore'); torch.set_num_threads(1)
    edges, dt = network(name), c.SYSTEMS[system] * stride; size = int(edges.max()) + 1
    base = 9_700_000 + 1000 * seed + 100 * list(c.SYSTEMS).index(system) + 10 * stride
    whole = c.add_noise(c.simulate(system, edges, size, base, dt=dt), 0.01, base)
    parts = [marked(edges, np.asarray(topology.piece(edges, base + k)[0]), whole) for k in range(6)]
    truth = c.simulate(system, edges, size, base + 200, dt=dt)
    start = sequence(c.add_noise(truth, 0.01, base + 200)[:1], edges)[0]
    try:
        found = select_graph_dmd(parts, target=start, delays=(1, 2), ridge=(1e-8,), time_step=dt)
        forecast = np.stack([graph.x.numpy() for graph in found.model.predict(start, c.STEPS)])
        result = c.relative_error(forecast, truth[1:]), found.settings['adjacency'], found.settings['filter_degree'], found.error
    except ValueError as error:
        result = np.inf, 'none', -1, np.nan
    rates = GraphRateBaseline(time_step=dt, adjacency='laplacian').fit(parts)
    forecast = np.stack([graph.x.numpy() for graph in rates.predict(start, c.STEPS)])
    return job, result, c.relative_error(forecast, truth[1:])


if __name__ == '__main__':
    # Twenty steps of three times the usual length need several hops. The simulation of the large hubs of an import graph is slow.
    names = {'IEEE 118-bus': (1, 3), 'mesh': (1, 3), 'hubs-2.5': (1, 3), 'scipy 1.18.0': (1,)}
    if len(sys.argv) > 2: names = {name: names[name] for name in sys.argv[2].split(',')}
    jobs = [(name, system, stride, seed) for name in names for stride in names[name] for system in c.SYSTEMS for seed in range(2)]
    largest = {name: np.bincount(network(name)[0]).max() for name in names}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for (name, system, stride, seed), found, rates in pool.map(cell, jobs):
            print(f'{name:14s} hub {largest[name]:3d} {system:9s} step x{stride} seed {seed}  search {found[0]:8.2g} ({found[1]}, {found[2]} hops, held-out {found[3]:.2g})  rates {rates:.2g}', flush=True)
