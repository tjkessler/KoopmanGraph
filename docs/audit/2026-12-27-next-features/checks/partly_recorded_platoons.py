"""Measured platoons in which some cars have no logger: keep these cars in the graph, or remove them?

Every car reads the one ahead. In each training recording of 4 to 7 cars, one or two random followers lose
their readings. The rule is then fitted in four ways and forecasts complete platoons of 9 to 11 cars over
30 s (root mean square errors, settings fixed beforehand).

Expected before the first run: kept cars cost little against complete data, and removed cars with a cut
chain are worse. Whether closing the chain, so that a car reads the next recorded one ahead, is worse too
was open.

Needs the folder with step2_ZalaZone.csv as PLATOONS.
"""
import os, sys, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'benchmarks/measured_networks'))
import numpy as np, torch, platoons as P
from concurrent.futures import ProcessPoolExecutor
from koopman_graph import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence


def reduced(whole, hidden, way):
    """The sequence of a platoon without the readings of some cars."""
    cars = whole.num_nodes; left = [k for k in range(cars) if k not in hidden]
    if way == 'complete data': return whole
    if way == 'cars kept in the graph': return whole.part(left)
    ahead = [(new, new - 1) for new, car in enumerate(left) if new and (way == 'removed, chain closed' or car - 1 in left)]
    return GraphSnapshotSequence.from_arrays(torch.stack([g.x[left] for g in whole]), torch.tensor(ahead, dtype=torch.long).reshape(-1, 2).T, node_type=whole[0].node_type[left], dtype=torch.float64)


WAYS = ('complete data', 'cars kept in the graph', 'removed, chain cut', 'removed, chain closed')


def run(job):
    train, test, hops, many, seed = job; warnings.simplefilter('ignore'); torch.set_num_threads(1); rng = np.random.default_rng(seed); found = {}
    whole = [P.sequence(k) for k in train]
    hidden = [set((1 + rng.permutation(len(k.cars) - 1)[:many]).tolist()) if len(k.cars) >= 3 + many else set() for k in train]
    for way in WAYS:
        model = GraphDMDBaseline(adjacency='random_walk', filter_degree=hops, delays=P.LAGS, ridge=1e-6, time_step=P.STEP, node_kinds=True)
        model.fit([reduced(k, h, way) for k, h in zip(whole, hidden)])
        errors = P.losses(P.forecasts(model, [P.sequence(k) for k in test], [P.starts(k) for k in test]), test)
        found[way] = (*P.total(errors), model._training.rows)
    return (hops, many, seed), found


if __name__ == '__main__':
    parts = [part for item in P.read(Path(os.environ['PLATOONS']) / 'step2_ZalaZone.csv') for part in P.stretches(item)]
    train, test = [k for k in parts if 3 <= len(k.cars) <= 7], [k for k in parts if len(k.cars) >= 9]
    print(len(train), 'stretches to fit,', len(test), 'to forecast; root mean square errors: speed of the last car, speed of all cars, gap of all cars')
    jobs = [(train, test, hops, many, seed) for hops in (1, 2) for many in (1, 2) for seed in range(5)]
    with ProcessPoolExecutor(3) as pool: results = list(pool.map(run, jobs))
    for hops in (1, 2):
        for many in (1, 2):
            here = [r for (h, m, _), r in results if (h, m) == (hops, many)]
            for way in WAYS:
                v = np.array([r[way] for r in here])
                print(f'{hops} hops, {many} of the followers without logger, {way:24s} median {np.round(np.median(v[:, :3], 0), 3)}  range of the speed of all cars {v[:, 1].min():.3f} to {v[:, 1].max():.3f}  rows {int(np.median(v[:, 3]))}')
