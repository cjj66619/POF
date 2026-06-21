import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# 假设你已经有了Pandas DataFrame格式的训练集和测试集
# X1, X2 是特征数据，y1 是训练集的目标值
# X4, X5 是测试集的特征数据，y2 是测试集的目标值
df2 = pd.read_csv('imut.csv')
selected_rows = df2.iloc[0::2, :]
selected_rows.to_csv('selected_data1.csv', index=False)
X1 = pd.read_csv('selected_data1.csv')
df0 = pd.read_csv('emgt.csv')
selected_rows = df0.iloc[0::10, :]  # 取从第二行开始的每五行，包括所有列
selected_rows.to_csv('selected_data2.csv', index=False)
X2 = pd.read_csv('selected_data2.csv')  # 第二个输入特征文件
df3 = pd.read_csv('idtk.csv')  # 输出特征文件
selected_rows = df3.iloc[0::2,:]
selected_rows.to_csv('selected_data3.csv', index=False)
y = pd.read_csv('selected_data3.csv')


X1 = X1.set_index(X1.index)  # 通常这里使用原始索引
X2 = X2.set_index(X2.index)
y = y.set_index(y.index)
# 找出 y 中非空的行索引
valid_indices = y.dropna().index
# 使用这些索引来选择 X1 和 X2 中的有效行
X1 = X1.loc[valid_indices]
X2 = X2.loc[valid_indices]
# 更新 y 以只包含非空行
y = y.loc[valid_indices]

y = y.iloc[:, 0].values
# 确保行数匹配
if X1.shape[0] == X2.shape[0] == y.shape[0]:
    print("行数匹配")
else:
    print("行数不匹配")

# 去除不需要的列
columns_to_drop_X1 =  [0,1,2,3,4,5,6,7,8,9,10,11,12,19,20,21,22,23,24]
# columns_to_drop_X1 =  [0,]
input_size1 = 6
X1 = X1.drop(X1.columns[columns_to_drop_X1], axis=1)

columns_to_drop_X2 = [0,9,11]#
input_size2 = 9
X2 = X2.drop(X2.columns[columns_to_drop_X2], axis=1)
Y=y
train_features = pd.concat([X1, X2], axis=1)

# 创建随机森林回归模型
rf = RandomForestRegressor(n_estimators=1000)

# 训练随机森林模型
rf.fit(train_features, Y)

# 获取特征重要性
feature_importances = rf.feature_importances_

# 将特征重要性与特征名称结合，创建一个DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': train_features.columns,  # 假设 train_features 包含了所有的特征列名
    'Importance': feature_importances
})

# 输出特征重要性
print("Feature Importances:")
print(feature_importance_df)