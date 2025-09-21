from __future__ import division
from __future__ import print_function

import argparse
import time
import networkx as nx
from networkx.algorithms.community import modularity
import numpy as np
import scipy.sparse as sp
import torch
from torch import optim
import pandas as pd
# import scanpy
import csv
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from dgl.data import CoraGraphDataset, CiteseerGraphDataset , PubmedGraphDataset


from model import GAER
# from optimizer import loss_function
# import torch.nn.modules.loss
import torch.nn.functional as F
# from algorithm

from cluster import community
from NMI import load_label, NMI, label_change
from Qvalue import Q
from evaluate_F1 import evaluate_communities
# from tsne import get_data,tsne_show
# from Qwepoch import Q_with_epoch

figcount = 0
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='gcn_vae', help="models used")
parser.add_argument('--seed', type=int, default=42, help='Random seed.')
parser.add_argument('--epochs', type=int, default=1500, help='Number of epochs to train.')
parser.add_argument('--hidden1', type=int, default=480, help='Number of units in hidden layer 1.')
parser.add_argument('--hidden2', type=int, default=64, help='Number of units in hidden layer 2.')
parser.add_argument('--lr', type=float, default=0.05, help='Initial learning rate.')
parser.add_argument('--dropout', type=float, default=0, help='Dropout rate (1 - keep probability).')
parser.add_argument('--dataset', type=str, default='cora', help='type of dataset.')
parser.add_argument('--cluster', type=str, default=408, help='Number of community')
parser.add_argument('--txtfilename', type=str, default='../result_TXT/cluster_3_DIP_test.txt', help='Location of the result file')


args = parser.parse_args()
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

def visualize_modularity_embeddings(embedding_without_mod, embedding_with_mod, labels=None):
    """
    Visualize node embeddings with and without modularity matrix.
    """
    # 使用同一个 TSNE 降维器进行对比
    tsne = TSNE(n_components=2, random_state=42)

    emb_no_mod_2d = tsne.fit_transform(embedding_without_mod)
    emb_with_mod_2d = tsne.fit_transform(embedding_with_mod)

    plt.figure(figsize=(12,5))

    # 未增加模块度矩阵
    plt.subplot(1,2,1)
    if labels is not None:
        sns.scatterplot(x=emb_no_mod_2d[:,0], y=emb_no_mod_2d[:,1], hue=labels, palette='tab10', s=50)
    else:
        plt.scatter(emb_no_mod_2d[:,0], emb_no_mod_2d[:,1], s=50)
    plt.title("Embeddings without Modularity Matrix")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")

    # 增加模块度矩阵
    plt.subplot(1,2,2)
    if labels is not None:
        sns.scatterplot(x=emb_with_mod_2d[:,0], y=emb_with_mod_2d[:,1], hue=labels, palette='tab10', s=50)
    else:
        plt.scatter(emb_with_mod_2d[:,0], emb_with_mod_2d[:,1], s=50)
    plt.title("Embeddings with Modularity Matrix")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")

    plt.tight_layout()
    plt.show()
def gaer_for(args):

    # columns = ['Source', 'Target']
    # data = pd.read_csv('../dataset/DWYG/DWYG_PPI.csv', names=columns, header=None)
    # graph = nx.Graph()
    # data_len = len(data)
    # for i in range(data_len):
    #     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])

########################################
# 未加权删除了节点的三大数据集
########################################
    # columns = ['Source', 'Target']
    # data = pd.read_csv('../dataset/Krogan/processed_Krogan_PPI.csv', names=columns, header=None)
    # graph = nx.Graph()
    # data_len = len(data)
    # for i in range(data_len):
    #     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])

    # columns = ['Source', 'Target']
    # data = pd.read_csv('../dataset/MIPs/delete_MIPS.csv', names=columns, header=None)
    # graph = nx.Graph()
    # data_len = len(data)
    # for i in range(data_len):
    #     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])

    # columns = ['Source', 'Target']
    # data = pd.read_csv('../dataset/DIPs/delete_DIP.csv', names=columns, header=None)
    # graph = nx.Graph()
    # data_len = len(data)
    # for i in range(data_len):
    #     graph.add_edge(data.iloc[i]['Source'], data.iloc[i]['Target'])
    #
    # columns = ['Source', 'Target', 'Weight']
    # data = pd.read_csv('../dataset/DWYG/process_weighted_PPI.csv', names=columns, header=None)
    # graph = nx.Graph()
    # edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    # graph.add_weighted_edges_from(edges)

    # columns = ['Source', 'Target', 'Weight']
    # data = pd.read_csv('../dataset/DWYG/DWYG_string_weighted_PPI.csv', names=columns, header=None)
    # graph = nx.Graph()
    # edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    # graph.add_weighted_edges_from(edges)

    # columns = ['Source', 'Target','Weight']
    # data = pd.read_csv('../dataset/Krogan/weighted_Krogan.csv', names=columns, header=None)
    # graph = nx.Graph()
    # edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    # graph.add_weighted_edges_from(edges)

########################################
# 加权删除了节点的三大数据集
########################################
    # columns = ['Source', 'Target','Weight']
    # data = pd.read_csv('../dataset/Krogan/processed_Krogan_pub_weighted_PPI.csv', names=columns, header=None)
    # graph = nx.Graph()
    # edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    # graph.add_weighted_edges_from(edges)

    # columns = ['Source', 'Target', 'Weight']
    # data = pd.read_csv('../dataset/MIPs/weight_delete_nodes_MIPS.csv', names=columns, header=None)
    # graph = nx.Graph()
    # edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    # graph.add_weighted_edges_from(edges)
    #
    columns = ['Source', 'Target', 'Weight']
    data = pd.read_csv('../dataset/DIPs/weighted_delete_DIP.csv', names=columns, header=None)
    graph = nx.Graph()
    edges = [(data.iloc[i]['Source'], data.iloc[i]['Target'], data.iloc[i]['Weight']) for i in range(len(data))]
    graph.add_weighted_edges_from(edges)

    # Draw the graph
    # plt.figure(figsize=(12, 8))
    # pos = nx.spring_layout(graph)  # positions for all nodes
    # nx.draw(graph, pos, with_labels=True, node_size=500, node_color='skyblue', font_size=10, font_weight='bold')
    # labels = nx.get_edge_attributes(graph, 'weight')
    # nx.draw_networkx_edge_labels(graph, pos, edge_labels=labels)
    # plt.title("Weighted PPI Network")
    # plt.show()

    print(sorted(graph.nodes()))
    sorted_nodes=sorted(graph.nodes())

    # expression_data = pd.read_csv('../gene_expression/combain_SL_GO_avgGene.txt', sep='\t', index_col=0, header=None)
    # expression_data = pd.read_csv('../gene_expression/Krogan_onehot_SLGO.txt', sep='\t', index_col=0, header=None)
    expression_data = pd.read_csv('../gene_expression/DIPS_onehot_SLGO.txt', sep='\t', index_col=0, header=None)
    # expression_data = pd.read_csv('../gene_expression/MIPS_onehot_SLGO.txt', sep='\t', index_col=0, header=None)
    # expression_data = pd.read_csv('../gene_expression/gene_expression_data.txt', sep='\t', index_col=0, header=None)
    # expression_data = expression_data.T

    # SLGO_data = pd.read_csv('../gene_expression/0.5_DWYG_SLGO_feature.txt', sep='\t', index_col=0, header=None)

    A = torch.Tensor(nx.adjacency_matrix(graph,nodelist=sorted(graph.nodes())).todense())
    A_orig = A.detach().numpy()
    # A_orig_ten = A.to(device)

    # A0 = (A != 0).float()

    K = 1 / (A.sum().item()) * (A.sum(dim=1).reshape(A.shape[0], 1) @ A.sum(dim=1).reshape(1, A.shape[0]))
    B = A - K
    B = B.to(device)
    # features = B

    # Extract node features
    # features = graph.ndata['feat']

    #基因特征矩阵与相似度矩阵连接作为大特征矩阵
    # features1 = expression_data.loc[sorted_nodes].values
    # features1 = torch.Tensor(features1).to(device)
    # #
    # features2 = SLGO_data.loc[sorted_nodes].values
    # features2 = torch.Tensor(features2).to(device)
    # #
    # features = torch.cat((features1, features2), 1)


    # #基因表达量矩阵
    features = expression_data.loc[sorted_nodes].values
    features = torch.Tensor(features).to(device)

    features = features.to(device)
    feats = torch.cat((features, B), 1)
    # feats = B
    # feats = features
    #
    # embedding_after = feats.detach().cpu().numpy()
    #
    # # feats 或 features 作为训练前 embedding
    # embedding_before = features.detach().cpu().numpy()
    # embedding_before = StandardScaler().fit_transform(embedding_before)
    #
    # visualize_modularity_embeddings(embedding_before, embedding_after, labels=None)

    in_dim = feats.shape[-1]
    #
    A = A + torch.eye(A.shape[0])
    D = torch.diag(torch.pow(A.sum(dim=1), -0.5))  # D = D^-1/2
    A_hat = D @ A @ D
    A_hat = A_hat.to(device)
    n_nodes, feat_dim = features.shape

    model = GAER(feat_dim, args.hidden1, args.hidden2, args.dropout)
    model.to(device)
    # opt = optim.Adam(model.parameters(), lr=args.lr)
    opt = optim.SGD(model.parameters(), lr=args.lr)



    for epoch in range(args.epochs):

        model.train()
        opt.zero_grad()
        recovered = model(A_hat=A_hat, x=features)
        recover= recovered[1]
        loss = F.mse_loss(input=recover, target=B)
        # loss = F.mse_loss(input=recovered[1], target=A_orig_ten)

        # loss = F.binary_cross_entropy_with_logits(input=F.sigmoid(recovered[1]), target=B)
        cur_loss = loss.item()
        print("Epoch:", '%04d' % (epoch + 1), "train_loss=", "{:.5f}".format(cur_loss))
        loss.backward()
        opt.step()
        # model.eval()
        if epoch == args.epochs - 1:
            hidemb = recovered[0].cpu()
            hidemb = hidemb.cpu()

            #连接相似度矩阵
            # hidemb = torch.cat((hidemb, features_12), 1)

            # 利用GMM可重叠聚类
            # 结果可视化
            # commu_pred = community(hidemb, args.cluster, sorted_nodes)
            # commu_pred = community(features, args.cluster, sorted_nodes)
            commu_pred = community(hidemb, args.cluster, sorted_nodes, method="dbscan")

            #结果存储在TXT文件中
            def save_community_to_file(commu_pred, filename):
                # 获取GMM结果字典
                node_clusters_dict = commu_pred['ClusterResult']

                # 创建一个反向字典，以簇为键，节点列表为值
                cluster_to_nodes = {}
                for node, clusters in node_clusters_dict.items():
                    for cluster in clusters:
                        if cluster not in cluster_to_nodes:
                            cluster_to_nodes[cluster] = []
                        cluster_to_nodes[cluster].append(node)

                # 创建一个列表来存储每一类的数据
                cluster_list = []
                with open(filename, 'w') as f:
                    for cluster, nodes in cluster_to_nodes.items():
                        node_set = set(nodes)  # 将节点列表转换为集合
                        cluster_list.append(node_set)  # 将集合添加到列表中
                        line = ' '.join(nodes) + '\n'  # 将节点名连接成字符串
                        f.write(line)  # 写入文件

                return cluster_list

            cluster_list = save_community_to_file(commu_pred, args.txtfilename)


            # 评估模块度
########################################
#有权重版本评估重叠图划分模块度
########################################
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

            # 计算并打印加权模块度
            # print("Weighted Modularity for Overlapping Clusters:", weighted_modularity_overlap(graph, cluster_list))
########################################
# 无权重版本评估重叠图划分模块度
########################################
            # def modularity_overlap(G, clusters):
            #     # 计算图中所有边的总数
            #     m = G.number_of_edges()
            #
            #     # 创建节点到簇的映射
            #     node_to_clusters = {}
            #     for cluster in clusters:
            #         for node in cluster:
            #             if node not in node_to_clusters:
            #                 node_to_clusters[node] = []
            #             node_to_clusters[node].append(frozenset(cluster))
            #
            #     # 初始化模块度值
            #     Q = 0
            #
            #     # 遍历每一个簇
            #     for cluster in clusters:
            #         # 对簇内的每一对节点进行计算
            #         for i in cluster:
            #             for j in cluster:
            #                 if i != j:
            #                     # 获取节点i和节点j之间的边是否存在
            #                     A_ij = 1 if G.has_edge(i, j) else 0
            #
            #                     # 计算节点i的度数，即节点i的所有连接边的数量
            #                     k_i = G.degree(i)
            #
            #                     # 计算节点j的度数，即节点j的所有连接边的数量
            #                     k_j = G.degree(j)
            #
            #                     # 计算节点i和节点j共同所属簇的数量
            #                     common_clusters = len(set(node_to_clusters[i]) & set(node_to_clusters[j]))
            #
            #                     # 累加模块度的值，调整贡献按共同簇的数量平均分配
            #                     Q += (A_ij - k_i * k_j / (2 * m)) / common_clusters
            #
            #     # 将累加的模块度值除以2m，以得到最终的模块度值
            #     Q /= (2 * m)
            #
            #     # 返回计算得到的模块度值
            #     return Q
            #
            #     # 计算并打印加权模块度
            # print("Modularity for Overlapping Clusters:", modularity_overlap(graph, cluster_list))

            #原GAER
            # commu_pred = community(hidemb, args.cluster)
            # kmeans_labels = commu_pred['KMeans']
            # # # agglomerative_labels = commu_pred['Agglomerative Clustering']
            # # # # dbscan_labels = commu_pred['DBSCAN']
            # # # gmm_labels = commu_pred['Gaussian Mixture']
            # # #
            # # 将聚类结果（标签数据）与节点名称组合成字典
            # # Combine sorted_nodes and kmeans_labels into a dictionary
            # kmeans_dict = {node: label for node, label in zip(sorted_nodes, kmeans_labels)}
            # #
            # # 初始化一个空的字典来存储每个类别对应的节点列表
            # category_dict = {}
            #
            # # 遍历kmeans_dict，将节点按类别标签分组
            # for node, label in kmeans_dict.items():
            #     if label not in category_dict:
            #         category_dict[label] = []
            #     category_dict[label].append(node)
            #
            #
            # # 打开一个txt文件，准备写入结果
            # with open(args.txtfilename, 'w') as file:
            #     # 遍历每个类别，将同一类别的节点写在同一行
            #     for label, nodes in category_dict.items():
            #         file.write(' '.join(nodes) + '\n')

            ground_truth_file = '../reference_complexes/CYC2008_complexes.txt'
            algorithm_result_file = args.txtfilename
            # algorithm_result_file = '../result_TXT/MIP_MCODE_result.txt'
            precision, recall, f1_score = evaluate_communities(ground_truth_file, algorithm_result_file)
            #
            print(f"Precision: {precision}")
            print(f"Recall: {recall}")
            print(f"F1 Score: {f1_score}")



    print("Optimization Finished!")


if __name__ == '__main__':
        gaer_for(args)







