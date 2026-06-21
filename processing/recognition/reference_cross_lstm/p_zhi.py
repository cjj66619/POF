from scipy import stats

# 给定的样本数据集
# sample1 = [0.13,0.12,0.13,0.12,0.12]
# sample2 = [0.15,0.14,0.13,0.13,0.13]
sample1 = [0.3,0.3,0.3,0.3,0.3]
sample2 = [0.31,0.33,0.33,0.31,0.3]
# 计算两组数据的平均值
mean1 = sum(sample1) / len(sample1)
mean2 = sum(sample2) / len(sample2)

# 使用scipy的ttest_ind函数来计算两个独立样本的t检验
t_stat, p_value = stats.ttest_ind(sample1, sample2)

print(f"样本1的平均值: {mean1}")
print(f"样本2的平均值: {mean2}")
print(f"t统计量: {t_stat}")
print(f"p值: {p_value}")