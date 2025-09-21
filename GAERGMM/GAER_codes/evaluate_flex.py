import networkx as nx
import pandas as pd

# 解析聚类结果文件
def parse_clustering_file(file_path):
    with open(file_path, 'r') as file:
        clusters = [line.strip().split() for line in file]
    return clusters


# 计算节点i对其社区ψ的局部贡献
def local_contribution(G, node, community, λ, κ):
    internal_edges = 0
    local_clustering_coeff = 0
    community_neighbors = 0

    for neighbor in G.neighbors(node):
        if neighbor in community:
            internal_edges += 1
            community_neighbors += 1

            # 检查是否存在邻居与社区中其他节点之间的边
            for other in community:
                if other != node and other != neighbor and G.has_edge(neighbor, other):
                    local_clustering_coeff += 1

    # 计算归一化的内部边数和局部聚类系数
    normalized_internal_edges = internal_edges / (len(community) - 1) if len(community) > 1 else 0
    normalized_clustering_coeff = local_clustering_coeff / community_neighbors if community_neighbors > 0 else 0

    LC = λ * normalized_internal_edges + (1 - λ) * community_neighbors - κ * normalized_clustering_coeff
    return LC


# 计算整个划分的Flex指标
def compute_flex(G, clustering_file_path, λ, κ):
    clusters = parse_clustering_file(clustering_file_path)
    flex_metric = 0

    for community in clusters:
        community_nodes = set(community)
        for node in community_nodes:
            flex_metric += local_contribution(G, node, community_nodes, λ, κ)

    return flex_metric
#
#
# # 示例用法
# # G = nx.karate_club_graph()  # 这里使用空手道俱乐部图作为示例
# columns = ['Source', 'Target']
# data = pd.read_csv('../dataset/DWYG/DWYG_PPI.csv', names=columns, header=None)
# graph = nx.Graph()
# data_len = len(data)
# for i in range(data_len):
#     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])
#
# # columns = ['Source', 'Target']
# # data = pd.read_csv('../dataset/Krogan/processed_Krogan_PPI.csv', names=columns, header=None)
# # graph = nx.Graph()
# # data_len = len(data)
# # for i in range(data_len):
# #     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])
#
# columns = ['Source', 'Target','Weight']
# data = pd.read_csv('../dataset/Krogan/processed_Krogan_pub_weighted_PPI.csv', names=columns, header=None)
# graph = nx.Graph()
# edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
# graph.add_weighted_edges_from(edges)
# #
# columns = ['Source', 'Target', 'Weight']
# data = pd.read_csv('../dataset/MIPs/weight_delete_nodes_MIPS.csv', names=columns, header=None)
# graph = nx.Graph()
# edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
# graph.add_weighted_edges_from(edges)

columns = ['Source', 'Target', 'Weight']
data = pd.read_csv('../dataset/DIPs/weighted_delete_DIP.csv', names=columns, header=None)
graph = nx.Graph()
edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
graph.add_weighted_edges_from(edges)

# columns = ['Source', 'Target', 'Weight']
# data = pd.read_csv('../dataset/DWYG/DWYG_string_weighted_PPI.csv', names=columns, header=None)
# graph = nx.Graph()
# edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
# graph.add_weighted_edges_from(edges)
#
#
clustering_file_path = '../result_TXT/DIP_ELF.txt'  # 替换为你的聚类结果文件路径
λ = 0.8
κ = 0.2

flex_value = compute_flex(graph, clustering_file_path, λ, κ)
print("给定划分的Flex指标:", flex_value)
#
def parse_clustering_file(file_path):
    with open(file_path, 'r') as file:
        clusters = [line.strip().split() for line in file]
    return clusters

def weighted_modularity_overlap(G, clusters):
    # 计算图中所有边的权重总和
    m = sum(d['weight'] for u, v, d in G.edges(data=True))

    # 创建节点到簇的映射
    node_to_clusters = {}
    for cluster in clusters:
        for node in cluster:
            if node not in node_to_clusters:
                node_to_clusters[node] = []
            node_to_clusters[node].append(frozenset(cluster))

    # 初始化模块度值
    Q = 0

    # 遍历每一个簇
    for cluster in clusters:
        # 对簇内的每一对节点进行计算
        for i in cluster:
            for j in cluster:
                if i != j:
                    # 获取节点i和节点j之间的边权重，如果没有边，则权重为0
                    A_ij = G[i][j]['weight'] if G.has_edge(i, j) else 0

                    # 计算节点i的加权度，即节点i的所有连接边的权重之和
                    k_i = sum(d['weight'] for _, _, d in G.edges(i, data=True))

                    # 计算节点j的加权度，即节点j的所有连接边的权重之和
                    k_j = sum(d['weight'] for _, _, d in G.edges(j, data=True))

                    # 计算节点i和节点j共同所属簇的数量
                    common_clusters = len(set(node_to_clusters[i]) & set(node_to_clusters[j]))

                    # 累加模块度的值，调整贡献按共同簇的数量平均分配
                    Q += (A_ij - k_i * k_j / (2 * m)) / common_clusters

    # 将累加的模块度值除以2m，以得到最终的模块度值
    Q /= (2 * m)

    # 返回计算得到的模块度值
    return Q

# 示例用法
# G = nx.karate_club_graph()  # 这里使用空手道俱乐部图作为示例
# for u, v, d in G.edges(data=True):
#     d['weight'] = 1  # 添加权重



clustering_file_path = '../result_TXT/DIP_ELF.txt'  # 替换为你的聚类结果文件路径
clusters = parse_clustering_file(clustering_file_path)

modularity_value = weighted_modularity_overlap(graph, clusters)
print("给定划分的加权模块度:", modularity_value)