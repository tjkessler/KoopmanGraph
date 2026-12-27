"""Share of recorded nodes whose neighbors were all recorded, in the parts that partial_network.py uses."""
from stable_rates import *
for name,edges in topology.load_networks().items():
    size=int(edges.max())+1; deg=np.bincount(edges[0],minlength=size); share=[]
    for seed in range(24):
        nodes,links=topology.piece(edges,8_000_000+seed,None); share.append((np.bincount(links[0],minlength=len(nodes))==deg[np.asarray(nodes)]).mean())
    print(f'{name:30s} {size} nodes, largest hub {deg.max()} links, parts of {len(nodes)} nodes: {100*np.mean(share):.0f}% complete (single parts {100*min(share):.0f} to {100*max(share):.0f}%)')
