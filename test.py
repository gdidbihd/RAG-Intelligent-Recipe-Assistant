import scipy.stats as stats

# 假设你的数据（3 次实验，PM-Adapter vs. DINO-LoRA 的 mAP）
# pm_adapter = [49.4, 49.0, 49.1]  # 你的方法
# dino_lora = [46.7, 47.1, 46.9]    # DINO-LoRA

pm_adapter = [70.4, 70.5, 70.3]  # 你的方法
dino_lora = [69.1, 69.0, 68.9]    # DINO-LoRA
#
# pm_adapter = [.704, .705, .703]  # 你的方法
# dino_lora = [.691, .690, .689]    # DINO-LoRA

# 配对 t 检验
t_stat, p_value = stats.ttest_rel(pm_adapter, dino_lora)
print(f"Paired t-test: p-value = {p_value:.4f}")

import numpy as np


# 计算均值
mean = np.mean(pm_adapter)
print(f"均值 (Mean) = {mean:.2f}")

# 计算方差（默认是样本方差，ddof=0）
variance = np.var(pm_adapter, ddof=1)  # ddof=1 表示无偏估计（样本方差）
print(f"方差 (Variance) = {variance:.4f}")

# 计算标准差
std_dev = np.std(pm_adapter, ddof=1)
print(f"标准差 (Standard Deviation) = {std_dev:.4f}")

import numpy as np


# 计算均值
mean = np.mean(dino_lora)
print(f"均值 (Mean) = {mean:.2f}")

# 计算方差（默认是样本方差，ddof=0）
variance = np.var(dino_lora, ddof=1)  # ddof=1 表示无偏估计（样本方差）
print(f"方差 (Variance) = {variance:.4f}")

# 计算标准差
std_dev = np.std(dino_lora, ddof=1)
print(f"标准差 (Standard Deviation) = {std_dev:.4f}")