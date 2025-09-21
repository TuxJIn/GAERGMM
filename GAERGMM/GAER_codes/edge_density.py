import pandas as pd
import networkx as nx

# Load the graph data
columns = ['Source', 'Target', 'Weight']
data = pd.read_csv('../dataset/DWYG/DWYG_string_weighted_PPI.csv', names=columns, header=None)
graph = nx.Graph()
edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
graph.add_weighted_edges_from(edges)


# Function to parse clustering file and return clusters
def parse_clustering_file(file_path):
    with open(file_path, 'r') as file:
        clusters = [line.strip().split() for line in file]
    return clusters


# Calculate edge density for each cluster
def calculate_cluster_densities(graph, clusters):
    cluster_densities = []
    for cluster in clusters:
        subgraph = graph.subgraph(cluster)  # Create a subgraph for the cluster
        num_nodes = len(subgraph)
        num_edges = subgraph.number_of_edges()

        # Edge density formula: actual edges / possible edges
        possible_edges = num_nodes * (num_nodes - 1) / 2 if num_nodes > 1 else 1
        edge_density = num_edges / possible_edges

        cluster_densities.append({
            'Cluster': cluster,
            'Edge Density': edge_density
        })
    return cluster_densities


# Load clusters and calculate densities
clustering_file_path = '../result_TXT/DWYG_test.txt'
clusters = parse_clustering_file(clustering_file_path)
densities = calculate_cluster_densities(graph, clusters)

# Display the densities
for i, density_info in enumerate(densities, start=1):
    print(f"Cluster {i}: Edge Density = {density_info['Edge Density']:.4f}")