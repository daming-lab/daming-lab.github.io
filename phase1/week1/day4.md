# Day 4: 实战：手写矩阵乘法 (循环版)

在 **AI Edge 知识图谱** 的 **同化与感性图式** 中，神经网络中近 90% 的算力都消耗在**矩阵乘法（GEMM - General Matrix Multiply）** 上。为了深刻建立对“计算密集型（Compute-Bound）”任务的直觉，我们需要从最朴素的 Python 三重循环开始，亲手实现并剖析矩阵乘法。

今天我们将探究矩阵乘法的 $O(N^3)$ 复杂度推导，以及朴素三重循环下的性能死穴。

---

## 1. 矩阵乘法的数学公式与复杂度

设矩阵 $A \in \mathbb{R}^{M \times K}$，矩阵 $B \in \mathbb{R}^{K \times N}$，其乘积矩阵 $C = A \cdot B \in \mathbb{R}^{M \times N}$。

### 1.1 核心数学公式：

$$C_{i, j} = \sum_{k=0}^{K-1} A_{i, k} \times B_{k, j} \quad (0 \le i < M, \; 0 \le j < N)$$

```
A 矩阵 (M x K)              B 矩阵 (K x N)              C 矩阵 (M x N)
+--------------+           +----+----+----+           +----+----+----+
| a_00 a_01 ...|     *     |b_00|b_01|... |     =     |c_00|c_01|... |
|  ...  ...    |           |b_10|b_11|... |           | ...| ...|    |
+--------------+           +----+----+----+           +----+----+----+
```

### 1.2 复杂度与 FLOPs 计算：

- **时间复杂度**：外层 $M$ 次，中层 $N$ 次，最内层 $K$ 次加乘。总复杂度为 **$O(M \times N \times K)$**。
- **总浮点运算量 (FLOPs)**：对于每个元素 $C_{i,j}$ 需要进行 $K$ 次乘法与 $K-1$ 次加法。
  $$\text{Total FLOPs} \approx 2 \times M \times N \times K$$

> [!NOTE]
> **规模爆炸**：
> 当 $M = N = K = 1024$ 时，总计算量为 $2 \times 1024^3 \approx \mathbf{2.14 \times 10^9 \text{ FLOPs (21.4 亿次浮点运算)}}$！

---

## 2. 朴素三重循环 (i-j-k) 的性能死穴

在纯 Python 中编写朴素三重循环：

```python
# 朴素 i-j-k 循环
for i in range(M):
    for j in range(N):
        for k in range(K):
            C[i][j] += A[i][k] * B[k][j]
```

### 致命的性能瓶颈：
1. **Python 解释器开销**：每一次 `for` 步进与变量访问都包含昂贵的 Python bytecode 解释与对象类型检查。
2. **Cache Miss 物理灾难**：在最内层 `k` 循环中，$B[k][j]$ 是**沿着列跨行读取**的（跨度为 $N \times 4$ 字节），导致 CPU L1 Data Cache 命中率跌落谷底！

---

## 3. 实战演练：手写 3 重循环 GEMM 与规模测试

我们编写 Python 代码手写朴素 GEMM，并测试矩阵规模 $N$ 从 32 增加到 128 时耗时呈 $N^3$ 几何飙升的现象。

```python
import numpy as np
import time

def matmul_naive_python(A: list, B: list, M: int, N: int, K: int) -> list:
    """
    纯 Python 朴素 i-j-k 3 重循环矩阵乘法
    """
    # 动态初始化 C 矩阵 [M, N]
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[i][k] * B[k][j]
            C[i][j] = acc
    return C

if __name__ == "__main__":
    print("=== 朴素 3 重循环矩阵乘法 (GEMM) 性能测试 ===")
    
    sizes = [32, 64, 128]
    
    for n in sizes:
        # 生成随机 Python 原生二维 List
        A = [[float(i + j) for j in range(n)] for i in range(n)]
        B = [[float(i * j) for j in range(n)] for i in range(n)]
        
        t0 = time.perf_counter()
        C = matmul_naive_python(A, B, n, n, n)
        t1 = time.perf_counter()
        
        elapsed_ms = (t1 - t0) * 1000
        flops = 2 * (n ** 3)
        gflops = (flops / (elapsed_ms / 1000.0)) / 1e9
        
        print(f"矩阵规模: {n:3d} x {n:3d} | 耗时: {elapsed_ms:8.2f} ms | 算力吞吐: {gflops:.6f} GFLOPS")

    print("\n[观察结论]: 当维度 N 翻倍时 (64 -> 128)，耗时增长了近 8 倍！完全符合 O(N^3) 理论预测。")
```

---

## 4. 思考与课后练习

### 思考题 1：调整循环顺序 (i-k-j) 的 Cache 优化
如果将朴素循环从 `i -> j -> k` 改写为 `i -> k -> j`：
```python
# 修改为 i-k-j 循环
for i in range(M):
    for k in range(K):
        r = A[i][k]
        for j in range(N):
            C[i][j] += r * B[k][j]
```
* **思考**：在最内层 `j` 循环中，$B[k][j]$ 和 $C[i][j]$ 的内存访问是否变为了连续行访问？在纯 Python/C 下这能带来多大的速度提升？

### 思考题 2：端侧芯片的 GFLOPS 算力对比
如果某 ARM CPU 的理论峰值算力为 $50 \text{ GFLOPS}$：
* 计算它处理一次 $1024 \times 1024$ 矩阵乘法理论上至少需要多少毫秒？

---

> [!IMPORTANT]
> **本节小结**：
> 矩阵乘法的复杂度为 **$O(N^3)$**。理解朴素三重循环在 Python 解释器与 CPU Cache 上的双重瓶颈，是切感受矢量化加速震撼效果的前提。
