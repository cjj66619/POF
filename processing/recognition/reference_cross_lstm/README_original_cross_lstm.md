# cross_Lstm — 基于 IMU + sEMG 的下肢关节力矩估计（Cross-Attention + LSTM）

> 本 README 由对项目源码与数据的逆向梳理整理而成。原始工程文件命名较乱（拼音 + 缩写混用），
> 这里统一解释每个文件、每个数据集、命名规则以及核心算法。

---

## 1. 这个项目在做什么

输入**穿戴式传感器信号**，预测**人体下肢关节力矩 (joint moment / inverse dynamics)**，是一个
**时序回归 (sequence-to-one regression)** 问题。

- **输入 1 — IMU（惯性测量单元）**：加速度计 + 陀螺仪信号（最终只用大腿 `thigh` 一段，6 维）。
- **输入 2 — sEMG（表面肌电）**：多块腿部肌肉的肌电信号（最终用 9 块肌肉，9 维）。
- **输出 — ID（Inverse Dynamics）**：某一个关节的力矩，每个模型一次只预测 **1 个关节**（`output_dim = 1`）。

核心思想：用 **Cross-Attention（交叉注意力）让 IMU 去"查询"EMG**，得到融合增强后的特征，再喂给
**两层 LSTM** 做回归。项目同时实现了三种对照模型（仅 EMG / 仅 IMU / IMU+EMG 融合）以及随机森林特征重要性分析，
用来证明"多模态融合 + 注意力"优于单模态。

---

## 2. 信号处理与命名规则（先看懂这个，再看代码就不乱了）

### 2.1 三类信号（前缀）
| 前缀 | 含义 | 维度（原始列） | 实际使用列 |
|------|------|----------------|------------|
| `imu` | IMU 信号 | 24 维：foot / shank / thigh / trunk 各有 Accel XYZ + Gyro XYZ | 仅保留 **thigh** 的 6 维 |
| `emg` | 表面肌电 | 11 块肌肉 | 去掉 gracilis、rightexternaloblique，保留 **9** 块 |
| `id`  | 关节力矩（标签） | 多个关节力矩 | 单列，作为回归目标 |

### 2.2 数据集划分（中间字母）
| 标记 | 含义 |
|------|------|
| `q`  | "normal" 合并训练集（由 `*_shu_ju_chu_li.m` 把 `*_normal/` 下所有受试者 .mat 合并而来），例：`imuq.csv` |
| `t`  | 训练集（另一组），例：`imut.csv` `emgt.csv` `idt.csv` |
| `y`  | 验证集（validation），例：`imuy.csv` `emgy.csv` |
| `ce_shi/` | 测试集，**按受试者分文件**（留一受试者交叉测试），例：`ce_shi/emg11.csv` |

### 2.3 目标关节（id 文件的后缀）
由 `fen_lie.m` 从完整 `id` 表中按列拆出 4 个关节力矩：

| 后缀 | 关节力矩列 | 含义 |
|------|------------|------|
| `hf` | `hip_flexion_r_moment`   | 髋关节屈伸 |
| `ha` | `hip_adduction_r_moment` | 髋关节内收/外展 |
| `k`  | `knee_angle_r_moment`    | 膝关节 |
| `a`  | `ankle_angle_r_moment`   | 踝关节 |

例：`idtha.csv` = 训练集 `t` 的 **髋内收(ha)** 力矩；`ce_shi/id24k.csv` = 受试者 24 的 **膝(k)** 力矩。

### 2.4 采样率对齐（关键）
EMG 原始采样率高（MATLAB 滤波里 `Fs = 1000`），IMU/ID 较低。代码用**下采样**对齐行数：
```python
imu : df.iloc[0::2,  :]   # 每 2 行取 1
emg : df.iloc[0::10, :]   # 每 10 行取 1
id  : df.iloc[0::2,  :]   # 每 2 行取 1
```
验证：`imut.csv`/`idt.csv` 各 45030 行，`emgt.csv` 225146 行（≈5×），下采样后三者行数一致。

---

## 3. 算法核心（cross.py / yanzheng_cross.py）

### 3.1 滑动窗口构造样本
`window_size = 15`。用长度 15 的滑动窗口把时序切成样本，标签取**窗口最后一个时刻**的关节力矩：
```
样本 i = IMU[i : i+15] , EMG[i : i+15]  →  y = ID[i+15-1]
```
得到形状 `(N, 15, 6)` 的 IMU 序列与 `(N, 15, 9)` 的 EMG 序列。
特征用 `StandardScaler` 标准化（按训练集 fit，验证集 transform）。

### 3.2 CrossAttention 模块
标准的多头注意力（这里 `num_heads = 1`），**Query 来自 IMU，Key/Value 来自 EMG**：

```text
Q = Linear(IMU)            # imu(6)  -> hidden(6)
K = Linear(EMG)            # emg(9)  -> hidden(6)
V = Linear(EMG)            # emg(9)  -> hidden(6)
attn = MultiheadAttention(Q, K, V)
out  = ReLU(Linear(attn))  # hidden -> 6
out  = LayerNorm(out + IMU)   # 残差连接 + 层归一化
```
直觉：用 IMU（运动学/姿态信息）作为查询，去 EMG（肌肉激活信息）里"对齐/挑选"相关内容，
输出与 IMU 同维(6)的"被肌电增强过的运动特征"。

### 3.3 主网络 SimpleAttentionRNN
```text
enhanced = CrossAttention(IMU, EMG, EMG)          # (N,15,6)
combine  = concat(enhanced, EMG)                   # (N,15,6+9=15)
out      = LSTM1(combine)   hidden=50, num_layers=2
out      = LSTM2(out[:,-1,:].unsqueeze(1))  hidden=50, num_layers=1
h        = tanh(Linear(50 -> 64))
h        = Dropout(0.4)
y_hat    = Linear(64 -> 1)
```
超参数：`hidden_dim=50`、`num_layers=2`、`dropout=0.4`、`lr=0.001`、`batch_size=50`、
`num_epochs=500`，损失 `MSELoss`，优化器 `Adam`。

### 3.4 训练策略
- 早停：验证 loss 连续 **50** 个 epoch 不下降则停止。
- 保存：只保存验证 loss 最优的权重（`torch.save`）。
- `cross.py` 会先 `load_state_dict('jha1.pth')` 做**预训练/迁移**，再继续训练并保存到 `chaq2.pth`。
- 评价指标：最终打印 RMSE，并换算成相对误差 `RMSE / (max-min) × 100%`。

---

## 4. 文件清单（逐个解释）

### 4.1 Python — 模型与分析
| 文件 | 作用 | 输入模态 | 备注 |
|------|------|----------|------|
| `cross.py` | **训练** Cross-Attention+LSTM 主模型 | IMU + EMG | 从 `jha1.pth` 迁移，存 `chaq2.pth` |
| `yanzheng_cross.py` | **验证/测试** 主模型 | IMU + EMG | 循环测试 6 个受试者(11,14,17,23,24,25)，输出平均 RMSE |
| `lstm2.py` | 对照模型：**仅 EMG** 的 LSTM | EMG | 存 `emgha4.pth`（无注意力） |
| `yan_zheng_lstm.py` | 验证对照模型：**仅 IMU** 的 LSTM | IMU | 加载 `imuha5.pth`，6 受试者平均 RMSE |
| `2.py` | 随机森林**特征重要性**（目标 `idtk`=膝） | IMU+EMG 拼接 | `RandomForestRegressor(1000)` |
| `zhong_yao_xing.py` | 随机森林特征重要性（目标 `idta`=踝） | 同上 | 与 `2.py` 仅目标不同 |
| `p_zhi.py` | 两组结果做 **t 检验**（求 p 值） | — | 统计显著性分析 |
| `mean.py` | 算一组结果的**均值 / 标准差** | — | 结果汇总用 |

> 注意：`.idea/.name` 显示工程入口名为 `aa.py`（仓库里未包含，应为某次实验脚本）。

### 4.2 MATLAB — 数据预处理（在采集端 `F:\shu_ju\...` 运行）
| 文件 | 作用 |
|------|------|
| `emg_lv_bo.m` | EMG **滤波**：4 阶 Butterworth 带通 30–300Hz → 整流(取绝对值) → 6Hz 低通平滑（标准 sEMG 包络提取） |
| `emg_shu_ju_chu_li.m` | 把 `emg1/` 下各 .mat 转 CSV、尾部补 4 行 0、合并成 `emgq.csv` |
| `i_shu_ju_chu_li.m` | 合并 `imu/` 下所有 .mat → `imuq.csv` |
| `id_shu_ju_chu_li.m` | 合并 `id/` 下所有 .mat（`dataTable`）→ `idq.csv` |
| `divisor.m` / `divisor.asv` | 把某受试者 id 数据每列**除以体重等常数**(如 68) 做归一化，存 `*_divided.mat` |
| `fen_lie.m` | 从合并后的 `idq.csv` 按列 `[8,9,17,19]` **拆分**出 hf/ha/k/a 四个关节目标文件 |

### 4.3 数据目录
| 目录 | 内容 |
|------|------|
| `emg/`, `emg_normal/`, `emg1/` | EMG 原始 / 归一 / 中间 .mat |
| `imu/`, `imu_normal/` | IMU .mat |
| `id/`, `id06`…`id30` | 各受试者关节力矩 .mat（按受试者编号） |
| `ce_shi/` | 测试集 CSV（按受试者：emg/imu/id + 关节后缀） |
| 根目录 `*.csv` | 由 MATLAB 生成、供 Python 直接读取的训练/验证 CSV |
| `selected_data*.csv` | 程序运行时**临时**下采样产物（可删除，会被重新生成） |

---

## 5. 列定义参考

**IMU (`imu*.csv`，24 列 + Header)**：`foot/shank/thigh/trunk` 各 `Accel_X/Y/Z`、`Gyro_X/Y/Z`。
代码 `columns_to_drop_X1=[0..12,19..24]` → 仅保留索引 13–18 = **thigh 的 6 维**。

**EMG (`emg*.csv`，11 列 + Header)**：`gastrocmed, tibialisanterior, soleus, vastusmedialis,
vastuslateralis, rectusfemoris, bicepsfemoris, semitendinosus, gracilis, gluteusmedius,
rightexternaloblique`。代码 `columns_to_drop_X2=[0,9,11]` → 去掉 Header、gracilis、rightexternaloblique，保留 **9 块肌肉**。

**ID (`id*.csv`)**：完整文件含 pelvis/hip/lumbar/knee/ankle 等多关节力矩；训练时只用 `fen_lie.m`
拆出的单列（hf/ha/k/a）。

---

## 6. 如何复现（推断的运行顺序）

1. **(MATLAB, 采集端)** `emg_lv_bo.m` → `*_shu_ju_chu_li.m` → `divisor.m` → `fen_lie.m`
   生成根目录所有 `imu*/emg*/id*.csv`。
2. **(Python, 训练)** 运行 `cross.py`（融合模型）/ `lstm2.py`（仅 EMG）；仅 IMU 模型对应权重 `imuha5.pth`。
   - 需要 GPU：代码大量使用 `.cuda()`。
   - 依赖：`torch, scikit-learn, pandas, numpy, scipy`。
3. **(Python, 测试)** 运行 `yanzheng_cross.py` / `yan_zheng_lstm.py`，对 6 个留出受试者求平均 RMSE。
4. **(分析)** `2.py`/`zhong_yao_xing.py` 看特征重要性，`p_zhi.py`/`mean.py` 做统计。

> ⚠️ 注意事项：
> - MATLAB 脚本里路径写死为 `F:\shu_ju\...`，复现时需改成本地路径。
> - `yanzheng_cross.py` 的 `model_path = '.pth'` 是占位符，需填入实际训练好的权重名。
> - 仓库未附带 `.pth` 权重，需自行训练生成。
> - Python 脚本假设 CSV 与脚本在同一工作目录。

---

## 7. 一句话总结
这是一个**多模态（IMU + sEMG）下肢关节力矩估计**项目：MATLAB 负责信号滤波/对齐/拆分，
Python 用 **Cross-Attention 融合 + 双层 LSTM** 做回归，并通过"仅 EMG / 仅 IMU / 融合"三种模型
和随机森林特征重要性、t 检验等手段验证多模态融合的有效性。
