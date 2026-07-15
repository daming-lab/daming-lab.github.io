# Day 4: 实战：手写矩阵乘法 (循环版)

## 今日目标
通过最原始的循环实现，直观感受大矩阵运算的量级与资源消耗。

## 详细任务

### 1. 矩阵乘法定义 (30 min)
- **复习数学逻辑**：$C[i][j] = \sum A[i][k] \times B[k][j]$。
- **复杂度分析**：记录三层嵌套循环的时间复杂度为 $O(N^3)$。

### 2. 代码实现 (60 min)
- **任务**：编写 `matmul_naive(A, B)` 函数。
    - A: (M, K), B: (K, N) -> C: (M, N)。
- **约束**：只能使用 Python 原生的列表或 `ndarray.tolist()`，严禁使用 NumPy 自带运算。

### 3. 实战练习 (60 min)
- **基准测试**：
    - 测试 N=100, N=200, N=500 时的运行时间。
    - 记录下 CPU 占用率与耗时曲线。
- **思考**：当 N=4096 (大语言模型常见维度) 时，你的电脑大概需要跑多久？

## 推荐阅读
- [Linear Algebra - Matrix Multiplication](https://en.wikipedia.org/wiki/Matrix_multiplication)

---
> [!WARNING]
> 不要设置太大的 N 值（如 > 1000），否则 Python 的执行效率可能会让你的电脑“假死”。
