import pandas as pd

# 读取相似度矩阵的CSV文件
similarity_matrix = pd.read_csv('../similarityMarix/0.5_combined_SLGO_matrix_others.csv', index_col=0)

# 创建一个空的列表来存储边
edges = []

# 遍历相似度矩阵的每个元素
for source in similarity_matrix.index:
    for target in similarity_matrix.columns:
        if source != target:  # 排除对角线元素
            weight = similarity_matrix.at[source, target]
            edges.append({'source': source, 'target': target, 'weight': weight})

# 创建一个DataFrame来存储边列表
edges_df = pd.DataFrame(edges)

# 将边列表写入新的CSV文件
edges_df.to_csv('../WeightedPPI/0.5_weightedPPI_others', index=False)