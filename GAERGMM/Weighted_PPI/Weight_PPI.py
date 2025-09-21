import pandas as pd

# 读取第一个CSV文件
df1 = pd.read_csv('../dataset/Krogan/Krogan.csv')

# 读取第二个CSV文件
df2 = pd.read_csv('../WeightedPPI/0.5_weightedPPI_others')

# 使用 merge 函数进行左连接以模拟 VLOOKUP 操作
merged_df = df1.merge(df2, on=['source', 'target'], how='left', suffixes=('', '_y'))

# 将 weight 列从第二个文件中的匹配值赋值到第一个文件的 weight 列
df1['weight'] = merged_df['weight_y']

# 将匹配不到的数据的 weight 列设置为 0
df1['weight'].fillna(0, inplace=True)

# 保存结果到一个新的CSV文件
df1.to_csv('../dataset/Krogan/weighted_Krogan.csv', index=False)

print("更新后的文件已保存为 'weighted_DIPs.csv'")