# Day 46: 矩阵乘法之分块 (Tiling) 策略

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，**矩阵乘法（GEMM - General Matrix Multiply）** 是神经网络（无论是 CNN 卷积还是 Transformer 大模型）中最消耗算力的算子。

今天我们将探讨为什么朴素的三重循环 GEMM 会遭遇灾难性的 Cache Miss，并深入研究工业级引擎（如 MNN、BLAS、OpenBLAS）中必用的 **矩阵分块（Tiling / Blocking）** 算法。

---

## 1. 朴素 $O(N^3)$ 三重循环的 Cache 崩溃痛点

矩阵乘法 $C = A \cdot B$，其中 $A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}, C \in \mathbb{R}^{M \times N}$：

```cpp
// 朴素 3 重循环
for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < K; k++) {
            C[i][j] += A[i][k] * B[k][j]; // 致命的跳跃读取!
        }
    }
}
```

### 为什么会发生 Cache 崩溃？
1. **$A[i][k]$ 的读取**：沿着行读取，在内存中是连续的，Cache 友好。
2. **$B[k][j]$ 的读取**：随着 $k$ 增加，$B[k][j]$ 必须**跨越整行（跳跃 $N \times 4$ 字节）**读取下一行的第 $j$ 列数据！
3. 当 $N = 1024$ 时，每次步进都需要跳跃 $4\text{ KB}$ 内存。L1 Cache 极其迅速地被填满并频繁剔除旧数据（Cache Thrashing）。**CPU 90% 的时间全在干等 DRAM 重新载入数据，Cache 命中率跌落至 10% 以下！**

---

## 2. 矩阵分块 (Tiling / Blocking) 的物理原理

为了让数据 100% 留在高速 Cache 中，**Tiling 分块算法** 采用了“分而治之”的思想：
> **将巨型 $M \times N \times K$ 矩阵切分为一堆小尺寸的子块（Tile Block），使得当前计算的子块 $A_{\text{sub}}$ 和 $B_{\text{sub}}$ 能够完整塞进 CPU L1/L2 Cache 中被反复读取，算完一个子块再换下一个！**

```
原巨型矩阵乘法:                      分块 (Tiling) 矩阵乘法:
+-------------------+   +--------+  -->  +---+---+   +---+---+
|                   |   |        |       |A00|A01| * |B00|B01| =  [ A00*B00 + A01*B10 ...]
|         A         | * |   B    |       +---+---+   +---+---+
|                   |   |        |       |A10|A11|   |B10|B11|
+-------------------+   +--------+       +---+---+   +---+---+
                                        (每个 Aij, Bij 小块都能完整塞进 L1 Cache!)
```

---

## 3. 多层级分块 (Multi-level Tiling) 结构

工业级高性能 GEMM 算子通常包含 5~6 重嵌套循环，对应 CPU 的不同缓存层级：

```mermaid
graph TD
    LoopL3["1. L3 / DRAM 分块循环 (nc = 0..N, step NC)<br/>切分出能放入 L3/DRAM 的大块"] --> LoopL2["2. L2 Cache 分块循环 (kc = 0..K, step KC)<br/>切分出能放入 L2 Cache 的 KC 块"]
    LoopL2 --> LoopL1["3. L1 Cache 分块循环 (mc = 0..M, step MC)<br/>切分出能放入 L1 Cache 的 MC 块"]
    LoopL1 --> LoopReg["4. 寄存器微 Kernel (Micro-kernel 4x4 / 8x8)<br/>完全装载进 ARM NEON 32 个矢量寄存器执行!"]
```

### 寄存器微 Kernel (Micro-kernel)
最内层的 $M_r \times N_r$（例如 $4 \times 4$）计算被称为 **Micro-kernel**：
- 4 个 NEON 向量寄存器保留输出 $C_{\text{micro}}$ 的 16 个累加值。
- 数据完全在寄存器内做高速 FMA 乘加，**零 Cache/DRAM 访问**！

---

## 4. 实战演练：手写分块 (Tiling) GEMM 算法

我们用 Python 编写朴素 GEMM 与 Tiled (分块) GEMM 算法，并在 $256 \times 256$ 矩阵上演练分块对计算性能的巨大提升。

```python
import numpy as np
import time

def gemm_naive(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """ 朴素 3 重循环 GEMM """
    M, K = A.shape
    K, N = B.shape
    C = np.zeros((M, N), dtype=np.float32)
    
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[i, k] * B[k, j]
            C[i, j] = acc
    return C

def gemm_tiled(A: np.ndarray, B: np.ndarray, block_size: int = 32) -> np.ndarray:
    """
    分块 (Tiling / Blocking) GEMM 算法
    将 M, N, K 切分为大小为 block_size 的子块
    """
    M, K = A.shape
    K, N = B.shape
    C = np.zeros((M, N), dtype=np.float32)
    
    # 6 重循环结构中的外侧分块 3 重循环
    for i0 in range(0, M, block_size):
        i1 = min(i0 + block_size, M)
        for j0 in range(0, N, block_size):
            j1 = min(j0 + block_size, N)
            for k0 in range(0, K, block_size):
                k1 = min(k0 + block_size, K)
                
                # 内侧块内计算 (完整命中 Cache!)
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        acc = C[i, j]
                        for k in range(k0, k1):
                            acc += A[i, k] * B[k, j]
                        C[i, j] = acc
    return C

if __name__ == "__main__":
    np.random.seed(42)
    N_size = 256
    A = np.random.normal(0, 1.0, size=(N_size, N_size)).astype(np.float32)
    B = np.random.normal(0, 1.0, size=(N_size, N_size)).astype(np.float32)
    
    # 1. 朴素 GEMM
    t0 = time.perf_counter()
    C_naive = gemm_naive(A, B)
    t1 = time.perf_counter()
    t_naive = (t1 - t0) * 1000
    
    # 2. Tiled GEMM (BlockSize=32)
    t0 = time.perf_counter()
    C_tiled = gemm_tiled(A, B, block_size=32)
    t1 = time.perf_counter()
    t_tiled = (t1 - t0) * 1000
    
    print("=== GEMM 矩阵乘法分块 (Tiling) 算法对比 ===")
    print(f"矩阵维度: {N_size} x {N_size}")
    print(f"1. 朴素 GEMM 耗时   : {t_naive:.2f} ms")
    print(f"2. Tiled GEMM 耗时  : {t_tiled:.2f} ms")
    print(f"加速比 (Speedup)   : {t_naive / t_tiled:.2f} x")
    print(f"数值最大偏差        : {np.max(np.abs(C_naive - C_tiled)):.6e}")
```

---

## 5. 思考与课后练习

### 思考题 1：Packing B (权重重排打包) 的作用
在实际 C++ 算子中，分块算法常常搭配 **Packing B** 操作：将子块 $B_{\text{sub}}$ 的内存格式从非连续的行存储打包重排为**物理内存连续的列块**。
* **思考**：为什么在多线程并发 GEMM 计算中，提前做一次 Packing B 能成倍提高 L1 Cache 的命中率？

### 思考题 2：如何根据 L1 Data Cache 导出 Block Size？
假设某 ARM Cortex CPU 的 L1 Data Cache 大小为 $32\text{ KB}$。我们希望分块矩阵 $A_{\text{sub}} (M_c \times K_c)$ 和 $B_{\text{sub}} (K_c \times N_c)$ 能够同时塞进 L1 Cache。
* 请手算推导：在 FP32 精度下，选择 $M_c = N_c = K_c = \text{BS}$ 时，$\text{BS}$ 的推荐上限值是多少？

---

> [!IMPORTANT]
> **本节小结**：
> 矩阵分块（Tiling）的本质是**“用 Cache 范围内的局部计算，消灭巨型矩阵在 DRAM 上的跨行跳跃”**。它是所有高性能 GEMM 算子的基石。
