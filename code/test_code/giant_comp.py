import networkx as nx

f = f'graphs/pajek/DCSB/0/5000 10 2 001.net.gz'
G = nx.Graph(nx.read_pajek(f))

print(f"Number of connected components: {nx.number_connected_components(G)}")
print(f"Size of largest giant component: {len(max(nx.connected_components(G), key=len))}")