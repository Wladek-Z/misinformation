import networkx as nx

f = f'graphs/pajek/ER/0/5000 00004.net.gz'
G = nx.Graph(nx.read_pajek(f))

print(f"Size of largest giant component: {len(max(nx.connected_components(G), key=len))}")