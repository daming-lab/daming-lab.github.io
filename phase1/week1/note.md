# 学习笔记


## python apis

- `id(element)` 可以查看引用的内存地址。
- `sys.getsizeof(element)` 可以查看引用的内存大小。

## numpy apis

| 命令 | 忽略 NaN 版本 | 描述 |
| :--- | :--- | :--- |
| `np.sum` | `np.nansum` | 计算元素之和 |
| `np.prod` | `np.nanprod` | 计算元素乘积 |
| `np.mean` | `np.nanmean` | 计算平均值 |
| `np.std` | `np.nanstd` | 计算标准差 |
| `np.var` | `np.nanvar` | 计算方差 |
| `np.min` | `np.nanmin` | 找到最小值 |
| `np.max` | `np.nanmax` | 找到最大值 |
| `np.argmin` | `np.nanargmin` | 找到最小值的索引 |
| `np.argmax` | `np.nanargmax` | 找到最大值的索引 |
| `np.median` | `np.nanmedian` | 计算中值 (中位数) |
| `np.percentile` | `np.nanpercentile` | 计算基于排名的百分位数统计 |
| `np.any` | N/A | 评估是否有任何元素为真 (True) |
| `np.all` | N/A | 评估是否所有元素都为真 (True) |

## 广播机制深层原理 (Broadcasting)

NumPy 的广播机制要求形状从**右向左**（Trailing Dimensions）对齐。

### 为什么是右对齐？

1. **逻辑一致性 (Semantic Logic)**:
   - 高维数据的特征维度通常在末尾。例如图像数据为 `(Batch, Height, Width, Channels)`。
   - 对 `Channels` (通道数) 进行操作时，偏移量数组形状通常为 `(Channels,)`。
   - 右对齐会自动补齐左侧维度为 `(1, 1, 1, Channels)`，使操作自然作用于通道维。

2. **内存效率 (Memory Efficiency)**:
   - NumPy 默认使用 **C-style (Row-major)** 布局，末尾维度在内存中是连续的。
   - 操作连续内存块可以利用 CPU 的 **SIMD** 指令和缓存优化，大幅提升性能。

3. **消除歧义 (Ambiguity Removal)**:
   - 规定从右向左对齐，使得维度自动补齐（从左侧补 1）的过程是唯一且确定的。
   - 避免了维度自动补齐方向不明导致的计算歧义。

### 广播兼容条件：
- 两个数组在对齐后的维度上，轴长度相等，或者其中一个轴长度为 1。
