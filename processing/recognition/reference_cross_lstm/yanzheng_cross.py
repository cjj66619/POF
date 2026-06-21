import sys
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import math
import numpy as np
learning_rate = 0.001  # 降低学习率
# batch_size = 100
batch_size = 50
num_epochs =500
window_size=15
total_rmse=0
# window_size=15
# 读取数据
for i in range(6):
    df2 = pd.read_csv('imuq.csv')
    selected_rows = df2.iloc[0::2, :]
    selected_rows.to_csv('selected_data1.csv', index=False)
    X1 = pd.read_csv('selected_data1.csv')
    df0 = pd.read_csv('emgq.csv')
    selected_rows = df0.iloc[0::10, :]  # 取从第二行开始的每五行，包括所有列
    selected_rows.to_csv('selected_data2.csv', index=False)
    X2 = pd.read_csv('selected_data2.csv')  # 第二个输入特征文件
    df3 = pd.read_csv('idqa.csv')  # 输出特征文件
    selected_rows = df3.iloc[0::2,:]
    selected_rows.to_csv('selected_data3.csv', index=False)
    y = pd.read_csv('selected_data3.csv')

    if i == 0:
        constant = 11
    elif i == 1:
        constant = 14
    elif i == 2:
        constant = 17
    elif i == 3:
        constant = 23
    elif i == 4:
        constant = 24
    elif i == 5:
        constant = 25
    # 读取CSV文件
    df4 = pd.read_csv(f'ce_shi/imu{constant}.csv')
    selected_rows = df4.iloc[0::2, :]
    selected_rows.to_csv('selected_data4.csv', index=False)
    X4 = pd.read_csv('selected_data4.csv')
    df5 = pd.read_csv(f'ce_shi/emg{constant}.csv')
    selected_rows = df5.iloc[0::10, :]  # 取从第二行开始的每五行，包括所有列
    selected_rows.to_csv('selected_data5.csv', index=False)
    X5 = pd.read_csv('selected_data5.csv')  # 第二个输入特征文件

    df6 = pd.read_csv(f'ce_shi/id{constant}ha.csv')  # 输出特征文件
    selected_rows = df6.iloc[0::2, :]
    selected_rows.to_csv('selected_data6.csv', index=False)
    y1 = pd.read_csv('selected_data6.csv')

    model_path= '.pth'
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

    X4 = X4.set_index(X4.index)  # 通常这里使用原始索引
    X5 = X5.set_index(X5.index)
    y1 = y1.set_index(y1.index)
    # 找出 y 中非空的行索引
    valid_indices = y1.dropna().index
    # 使用这些索引来选择 X1 和 X2 中的有效行
    X4 = X4.loc[valid_indices]
    X5 = X5.loc[valid_indices]
    # 更新 y 以只包含非空行
    y1 = y1.loc[valid_indices]
    # 去除不需要的列
    columns_to_drop_X1 =  [0,1,2,3,4,5,6,7,8,9,10,11,12,19,20,21,22,23,24]
    # columns_to_drop_X1 =  [0,]
    input_size1 = 6
    X1 = X1.drop(X1.columns[columns_to_drop_X1], axis=1)
    X4 = X4.drop(X4.columns[columns_to_drop_X1], axis=1)
    columns_to_drop_X2 = [0,9,11]#
    input_size2 = 9
    X2 = X2.drop(X2.columns[columns_to_drop_X2], axis=1)
    X5 = X5.drop(X5.columns[columns_to_drop_X2], axis=1)
    Y=y
    Y1=y1
    # 找出整个DataFrame中的最小值和最大值
    max_value = Y.max().max()

    X1s=[]
    X2s=[]
    Ys=[]
    for start in range(X1.shape[0]-window_size+1):
        XX1=X1.iloc[start:start+window_size]
        X1s.append(XX1)
        XX2 = X2.iloc[start:start + window_size]
        X2s.append(XX2)
        YY = Y.iloc[window_size+start-1]
        Ys.append(YY)
    X1s=np.array(X1s).reshape(-1,window_size*input_size1)
    X1s = pd.DataFrame(X1s)
    X2s=np.array(X2s).reshape(-1,window_size*input_size2)
    X2s = pd.DataFrame(X2s)
    Ys=np.array(Ys)
    Ys = pd.DataFrame(Ys)


    X4s=[]
    X5s=[]
    Y1s=[]
    for start in range(X4.shape[0]-window_size+1):
        XX4=X4.iloc[start:start+window_size]
        X4s.append(XX4)
        XX5 = X5.iloc[start:start + window_size]
        X5s.append(XX5)
        YY1 = Y1.iloc[window_size+start-1]
        Y1s.append(YY1)
    X4s=np.array(X4s).reshape(-1,window_size*input_size1)
    X4s = pd.DataFrame(X4s)
    X5s=np.array(X5s).reshape(-1,window_size*input_size2)
    X5s = pd.DataFrame(X5s)
    Y1s=np.array(Y1s)
    Y1s = pd.DataFrame(Y1s)
    min_value = Ys.min().min()
    total = X1.shape[0]
    train_features1 = X1s.iloc[:].values.astype(float)
    train_features2 = X2s.iloc[:].values.astype(float)
    train_labels = Ys.iloc[:].values.astype(float)
    total1 = X4.shape[0]
    val_features1 = X4s.iloc[:].values.astype(float)
    val_features2 = X5s.iloc[:].values.astype(float)
    val_labels = Y1s.iloc[:].values.astype(float)
    scaler1 = StandardScaler()
    train_features1 = scaler1.fit_transform(train_features1).reshape(-1, window_size, X1.shape[1])
    val_features1 = scaler1.transform(val_features1).reshape(-1, window_size, X1.shape[1])
    scaler2 = StandardScaler()
    train_features2 = scaler2.fit_transform(train_features2).reshape(-1, window_size, X2.shape[1])
    val_features2 = scaler2.transform(val_features2).reshape(-1, window_size, X2.shape[1])
    class CustomDataset(Dataset):
        def __init__(self, features1, features2, labels):
            self.features1 = torch.tensor(features1, dtype=torch.float32)
            self.features2 = torch.tensor(features2, dtype=torch.float32)
            self.labels = torch.tensor(labels, dtype=torch.float32).view(-1, 1)

        def __len__(self):
            return len(self.features1)

        def __getitem__(self, idx):
            return (self.features1[idx], self.features2[idx]), self.labels[idx]


    # 创建训练和验证数据集
    train_dataset = CustomDataset(train_features1, train_features2, train_labels)
    val_dataset = CustomDataset(val_features1, val_features2, val_labels)

    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    class CrossAttention(nn.Module):
        def __init__(self,inputsize1, hidden_dim, inputsize2,num_heads=1, dropout_rate=0):
            super(CrossAttention, self).__init__()
            assert hidden_dim % num_heads == 0, "Hidden dim must be divisible by number of heads"
            self.hidden_dim = hidden_dim
            self.num_heads = num_heads
            self.head_dim = hidden_dim // num_heads
            # 定义查询、键、值的线性变换
            # 定义查询、键、值的线性变换层
            self.query_layer = nn.Linear(inputsize1, hidden_dim)
            self.key_layer = nn.Linear(inputsize2, hidden_dim)
            self.value_layer = nn.Linear(inputsize2, hidden_dim)
            # 定义输出层
            self.out_layer = nn.Linear(hidden_dim, inputsize1)
            # 定义dropout层
            self.dropout = nn.Dropout(p=dropout_rate)
            # 定义多头注意力机制层
            self.multihead_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,  # 使用hidden_dim作为embed_dim
                num_heads=num_heads,
                dropout=dropout_rate,
                bias=False)
            self.activation = nn.ReLU()
            self.norm = nn.LayerNorm(inputsize1)
        def forward(self, query, key, value):
            aa=query
            # 应用查询、键、值的线性变换
            query = self.query_layer(query)
            key = self.key_layer(key)
            value = self.value_layer(value)
            # 调整维度以适应多头注意力机制
            query = query.view(query.size(0), -1, self.hidden_dim)
            key = key.view(key.size(0), -1, self.hidden_dim)
            value = value.view(value.size(0), -1, self.hidden_dim)
            # 使用多头注意力机制计算注意力输出
            attn_output, _ = self.multihead_attention(query, key, value)
            # 调整维度回原始形状
            attn_output = attn_output.view(-1, query.size(1), self.hidden_dim)
            # 应用dropout
            attn_output = self.dropout(attn_output)
            # 应用输出层
            out = self.out_layer(attn_output)
            # 应用激活函数
            out = self.activation(out)
            # # 残差连接和层归一化
            out = self.norm(out+aa)
            return out
    # RNN模型需要修改以接受两个输入
    class SimpleAttentionRNN(nn.Module):
        def __init__(self, input_size1, input_size2, hidden_dim, num_layers, output_dim, dropout_rate):
            super(SimpleAttentionRNN, self).__init__()
            self.attention = CrossAttention(input_size1,input_size1,input_size2)
            self.lstm1 = nn.LSTM(input_size=input_size1+input_size2,hidden_size=hidden_dim,num_layers=num_layers,batch_first=True)
            self.lstm2 = nn.LSTM(input_size=hidden_dim,hidden_size=hidden_dim,num_layers=1,batch_first=True)
            self.fc = nn.Linear(hidden_dim,64)
            self.dropout = nn.Dropout(p=dropout_rate)
            self.output = nn.Linear(64, output_dim)
        def forward(self, imu,emg):
            enhanced_features = self.attention(imu,emg,emg)
            combine = torch.cat((enhanced_features,emg), dim=2)
            # combine = torch.cat((imu, emg), dim=2)
            output, (hn, cn) = self.lstm1( combine )
            last_output = output[:, -1, :]
            output, (hn, cn) = self.lstm2(last_output.unsqueeze(1))
            last_output = output[:, -1, :]
            fc_output = torch.tanh(self.fc(last_output))
            dropout_output = self.dropout(fc_output)
            final_output = self.output(dropout_output)
            return final_output
    # input_size1 = 12

    hidden_dim = 50
    num_layers = 2  # LSTM层的数量
    output_dim = 1  # 输出数据的维度
    dropout_rate = 0.4
    model = SimpleAttentionRNN(input_size1, input_size2,  hidden_dim, num_layers, output_dim, dropout_rate).cuda()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    break_flag=False
    best_loss = float('inf')
    # 训练循环

    model.load_state_dict(torch.load(model_path))

    # 设置为评估模式
    model.eval()

    # 定义损失函数
    criterion = nn.L1Loss().cuda()
    criterion2 =  nn.MSELoss().cuda()
    # 验证集数据加载器
    # val_loader = ...  # 你需要定义你的验证数据加载器
    # 验证过程
    val_loss = 0.0
    val_loss2 = 0.0
    all_outputs = []
    all_targets = []

    with torch.no_grad():
        for (test_input1, test_input2), test_targets in val_loader:
            test_input1 = test_input1.cuda()
            test_input2 = test_input2.cuda()
            test_targets = test_targets.cuda()
            test_outputs = model(test_input1, test_input2)

            loss = criterion(test_outputs, test_targets)
            loss2 = criterion2(test_outputs, test_targets)

            val_loss += loss.item()
            val_loss2 += loss2.item()

            # 收集输出和目标以计算 PCC
            all_outputs.append(test_outputs.cpu().numpy())
            all_targets.append(test_targets.cpu().numpy())

    # 计算 MAE
    print("  ")
    # 计算 RMSE
    rmse = val_loss2 / len(val_loader)
    rmse = rmse ** 0.5
    total_rmse += rmse
    print(f"rmse: {rmse:.2f}")
average_rmse = total_rmse / 6

# 打印平均RMSE
print(f"Average RMSE over 6 iterations: {average_rmse:.3f}")