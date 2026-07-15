import math
import numpy as np
from scipy.special import softmax as sp_softmax

def softmax(n_list: list) -> list:
    softmax_list = []
    total = sum(math.exp(x) for x in n_list)
    for i in n_list:
        softmax_list.append(math.exp(i)/total)
    return softmax_list

def softmax_stable(n_list: list) -> list:
    max_val = max(n_list)
    softmax_list = []
    total = sum(math.exp(x-max_val) for x in n_list)
    for i in n_list:
        softmax_list.append(math.exp(i-max_val)/total)
    return softmax_list

# --- 可视化输出部分 ---
test_data = [1, 2, 3]

print("="*40)
print(f"🚀 Softmax 算法对比测试")
print(f"输入向量: {test_data}")
print("-" * 40)

print(f"🔹 1. 基础实现 (Basic):")
print(f"   {softmax(test_data)}")

print(f"\n✅ 2. 数值稳定版 (Stable):")
print(f"   {softmax_stable(test_data)}")

print(f"\n📦 3. SciPy 官方标准版:")
print(f"   {sp_softmax(test_data)}")
print("="*40)