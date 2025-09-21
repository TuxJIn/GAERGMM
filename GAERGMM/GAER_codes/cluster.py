import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
################################################################
#原GAER
################################################################


def community(z, clusters, sorted_nodes, method="gmm", threshold=0.02):

    z = z.detach().numpy()

    node_clusters_dict = {}

    if method.lower() == "kmeans":
        kmeans = KMeans(n_clusters=clusters, n_init=10, max_iter=300, tol=1e-4, verbose=0)
        labels = kmeans.fit_predict(z)
        for i, node in enumerate(sorted_nodes):
            node_clusters_dict[node] = [int(labels[i])]

    elif method.lower() == "agglomerative":
        agg = AgglomerativeClustering(n_clusters=clusters)
        labels = agg.fit_predict(z)
        for i, node in enumerate(sorted_nodes):
            node_clusters_dict[node] = [int(labels[i])]

    elif method.lower() == "dbscan":
        dbscan = DBSCAN(eps=0.06, min_samples=3)
        labels = dbscan.fit_predict(z)
        # -1 表示噪声点，仍然保留
        for i, node in enumerate(sorted_nodes):
            node_clusters_dict[node] = [int(labels[i])]

    elif method.lower() == "gmm":
        gmm = GaussianMixture(n_components=clusters, covariance_type='full')
        gmm.fit(z)
        membership_probabilities = gmm.predict_proba(z)

        overlapping_clusters = []
        for i, probs in enumerate(membership_probabilities):
            cluster_indices = np.where(probs > threshold)[0]
            overlapping_clusters.append((i, cluster_indices.tolist()))

        for node, cluster_indices in overlapping_clusters:
            node_name = sorted_nodes[node]
            node_clusters_dict[node_name] = cluster_indices

    else:
        raise ValueError(f"Unknown clustering method: {method}")

    return {"ClusterResult": node_clusters_dict}


################################################################
#GMM聚类
################################################################

# def community(z, clusters,sorted_nodes):
# # 使用 GMM 进行软聚类
#
#     # z = z.detach().numpy()
#     z = z.cpu().numpy()
#     # tsne = TSNE(n_components=3, random_state=42)
#     # Z_embedded = tsne.fit_transform(z)
#
#     gmm = GaussianMixture(n_components=clusters, covariance_type='full')
#     gmm_labels = gmm.fit(z)
#     # gmm.fit(Z_embedded)
#     # 获取每个节点属于每个簇的概率
#     membership_probabilities = gmm.predict_proba(z)
#     # membership_probabilities = gmm.predict_proba(Z_embedded)
#     # 设定一个阈值来决定节点属于哪些簇
#     threshold = 0.02
#     overlapping_clusters = []
#     for i, probs in enumerate(membership_probabilities):
#         cluster_indices = np.where(probs > threshold)[0]
#         overlapping_clusters.append((i, cluster_indices.tolist()))
#
#     # 输出每个节点及其所属的簇
#     # for node, clusters in overlapping_clusters:
#     #     print(f"Node {node} is in clusters {clusters}")
#
#
#
#     # 构造一个字典，将节点的位序替换为节点名称
#     node_clusters_dict = {}
#     for node, cluster_indices in overlapping_clusters:
#         node_name = sorted_nodes[node]
#         node_clusters_dict[node_name] = cluster_indices
#
#
#     return{
#         'GMM':node_clusters_dict
#     }

#默认的GMM算法
# def community(z, clusters, sorted_nodes):
#     z = z.detach().numpy()
#     gmm = GaussianMixture(n_components=clusters, covariance_type='full')
#     gmm_labels = gmm.fit_predict(z)
#
#     node_clusters_dict = {}
#     for node, cluster in enumerate(gmm_labels):
#         node_name = sorted_nodes[node]
#         node_clusters_dict[node_name] = [cluster]  # Store as a list
#
#     return {
#         'GMM': node_clusters_dict
#     }












##########
#可视化图的操作
##########
# # 1. 使用t-SNE将数据降维到3维
    # tsne = TSNE(n_components=3, random_state=42, init='random', learning_rate=200.0)
    # z_3d = tsne.fit_transform(z)
    #
    # # 2. 将每个数据点的标签进行编码，将所有可能的簇标签展平
    # cluster_labels = np.zeros(len(sorted_nodes))  # 默认每个节点的标签为0（可以修改为其他值）
    #
    # # 3. 处理每个节点的多个簇标签
    # # 我们用 LabelEncoder 将所有簇标签转化为数字，并将数据点分配给多个簇时进行混合颜色显示
    # all_labels = []
    # for node_idx, cluster_indices in overlapping_clusters:
    #     all_labels.extend(cluster_indices)  # 将节点所属的所有簇加入列表
    # label_encoder = LabelEncoder()
    # label_encoder.fit(all_labels)
    # encoded_labels = label_encoder.transform(all_labels)
    #
    # # 为每个节点分配一个“聚类”标签
    # node_to_cluster_labels = {node_idx: [] for node_idx in range(len(sorted_nodes))}
    # idx = 0
    # for node_idx, cluster_indices in overlapping_clusters:
    #     node_to_cluster_labels[node_idx].extend(cluster_indices)
    #
    # # 4. 创建一个DataFrame来存储降维后的坐标和聚类标签
    # df = pd.DataFrame(z_3d, columns=['TSNE1', 'TSNE2', 'TSNE3'])
    #
    # # 每个数据点有多个标签，选择一个主要标签（例如第一个簇）来作为颜色
    # df['Cluster'] = [node_to_cluster_labels[node_idx][0] for node_idx in range(len(sorted_nodes))]
    #
    # # 5. 绘制 3D 散点图
    # fig = plt.figure(figsize=(10, 8))
    # ax = fig.add_subplot(111, projection='3d')
    #
    # # 为每个簇选择不同的颜色
    # scatter = ax.scatter(df['TSNE1'], df['TSNE2'], df['TSNE3'], c=df['Cluster'], cmap='Set2', s=100, marker='o')
    #
    # # 6. 为每个节点添加标签
    # # for i, node_name in enumerate(sorted_nodes):
    # #     ax.text(df.iloc[i]['TSNE1'], df.iloc[i]['TSNE2'], df.iloc[i]['TSNE3'], node_name, fontsize=9)
    #
    # # 7. 设置图表的标题和轴标签
    # ax.set_title(f"DIP", fontsize=14)
    # ax.set_xlabel('X', fontsize=12)
    # ax.set_ylabel('Y', fontsize=12)
    # ax.set_zlabel('Z', fontsize=12)
    #
    # # 8. 添加图例
    # legend1 = ax.legend(*scatter.legend_elements(), title="Cluster")
    # ax.add_artist(legend1)
    #
    # # 9. 显示图形
    # plt.show()

    # # 1. 使用 t-SNE 将数据降维到 2D
    # tsne = TSNE(n_components=2, random_state=42, init='random', learning_rate=200.0)
    # z_2d = tsne.fit_transform(z)
    #
    # # 2. 创建一个 DataFrame 存储降维后的坐标
    # df = pd.DataFrame(z_2d, columns=['TSNE1', 'TSNE2'])
    #
    # # 3. 处理每个节点的聚类标签，选择第一个簇标签作为颜色标签
    # cluster_labels = [clusters[0] if clusters else -1 for _, clusters in overlapping_clusters]
    # df['Cluster'] = cluster_labels
    #
    # # 4. 绘制 2D 散点图
    # plt.figure(figsize=(10, 8))
    # scatter = plt.scatter(df['TSNE1'], df['TSNE2'], c=df['Cluster'], cmap='Set2', s=100, alpha=0.7)
    #
    # # # 5. 为每个节点添加标签
    # # for i, node_name in enumerate(sorted_nodes):
    # #     plt.text(df.iloc[i]['TSNE1'], df.iloc[i]['TSNE2'], node_name, fontsize=9, ha='right')
    #
    # # 6. 设置图表标题和标签
    # plt.title("DIP", fontsize=14)
    # plt.xlabel("X", fontsize=12)
    # plt.ylabel("Y", fontsize=12)
    #
    # # 7. 添加图例
    # legend1 = plt.legend(*scatter.legend_elements(), title="Cluster")
    # plt.gca().add_artist(legend1)
    #
    # # 8. 显示图形
    # plt.show()