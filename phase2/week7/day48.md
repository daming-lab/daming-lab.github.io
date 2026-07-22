# Day 48: GPU 并行模型 (Metal/Vulkan) 基础

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，当模型处于 **Compute-bound（算力密集型）** 阶段（如 YOLO 目标检测或 LLM 的 Prefill 预填充阶段）时，移动端 **GPU（Apple Metal / Qualcomm Adreno / ARM Mali）** 是超越 CPU 算力瓶颈的核心战场。

今天我们将探究移动端 GPU 的 **TBDR（贴片延迟渲染）微架构**，以及基于 **Metal / Vulkan Compute** 的线程网格（Thread Grid）并行计算模型。

---

## 1. 移动端 GPU 特有架构：TBDR (Tile-Based Deferred Rendering)

与桌面端 GPU（NVIDIA / AMD 采用 IMM 立即渲染）不同，为了在受限的功耗下节省极其昂贵的 DRAM 显存带宽，几乎所有智能手机 GPU 均采用了 **TBDR 架构**：

```mermaid
graph TD
    subgraph IMM["桌面端 GPU (IMM 架构 - 频繁读写 DRAM)"]
        DRAM1["全局显存 DRAM"] --> Core1["CUDA Core 运算"] --> DRAM1
    end

    subgraph TBDR["移动端 GPU (TBDR 架构 - 贴片 SRAM 极速运算)"]
        DRAM2["全局显存 DRAM"] --> TileMemory["片上 Tile SRAM (极速, 几百KB)"]
        TileMemory <--> GPUCore["GPU Compute Unit (处理 16x16 Tile)"]
        GPUCore --> OutputDRAM["仅在计算完成后写回 1 次 DRAM"]
    end
```

### TBDR 的物理优势：
- 移动端 GPU 将大矩阵/图像切割成一个个小 **Tiles (如 $16 \times 16$ 像素块)**。
- 整个 Tile 的矩阵乘法与激活函数全部在物理靠近 Core 的片上 **Tile SRAM** 内部高速完成，算完后才写回 DRAM，**节省了高达 80% 的外部显存带宽**！

---

## 2. GPU 计算线程模型 (Compute Threading Model)

无论是 iOS 的 **Metal** 还是 Android 的 **Vulkan / OpenCL**，其 GPU 计算内核（Compute Shader）都遵循统一的三级并行分层：

```
全局网格 (Grid): 覆盖整个 Output 矩阵尺寸 (如 512 x 512)
  │
  ├── 线程组 0,0 (Threadgroup / Workgroup): 大小 16 x 16 (共享 256 个线程的 Shared Memory)
  │      ├── 线程 (Thread 0,0)  <-- 对应单个 GPU 核心计算指令
  │      ├── 线程 (Thread 0,1)
  │      └── ...
  └── 线程组 0,1
```

### 2.1 核心概念

- **Thread (线程)**：GPU 的最小执行指令单元，处理输出矩阵中的 1 个元素。
- **Threadgroup / Workgroup (线程组)**：一组在同一个 GPU 算力核心（Compute Unit）上并发执行的线程集合（如 $16 \times 16 = 256$ 个线程）。**同一 Threadgroup 内的线程可以共享极高速的 Threadgroup Memory（SRAM）并进行屏障同步（Barrier Sync）**。
- **Grid (网格)**：覆盖整个输入输出张量的全局三维线程空间。

---

## 3. iOS Metal Shading Language (MSL) 矩阵乘法 Kernel 原理

我们以苹果 iOS **Metal Shading Language (MSL)** 为例，看一个 GPU 矩阵乘法的 Compute Kernel 是如何编写的：

```cpp
#include <metal_stdlib>
using namespace metal;

// 标识为一个 GPU Compute Kernel
kernel void matmul_kernel(
    device const float* A [[buffer(0)]],        // 输入矩阵 A (Global Memory)
    device const float* B [[buffer(1)]],        // 输入矩阵 B (Global Memory)
    device float* C       [[buffer(2)]],        // 输出矩阵 C (Global Memory)
    constant uint& K      [[buffer(3)]],        // 矩阵维数 K
    uint2 thread_pos      [[thread_position_in_grid]] // 全局线程坐标 (x, y)
) {
    uint row = thread_pos.y; // 对应 C 的行
    uint col = thread_pos.x; // 对应 C 的列

    float acc = 0.0;
    for (uint k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * K + col];
    }

    C[row * K + col] = acc;
}
```

> [!NOTE]
> **关键字解析**：
> - `[[buffer(N)]]`：绑定 CPU 传入的物理内存地址。
> - `[[thread_position_in_grid]]`：GPU 自动为当前线程注入的 2D 坐标 `(col, row)`。成千上万个线程在 GPU 上**完全并行**执行该 `matmul_kernel`！

---

## 4. 实战演练：Python 仿真 GPU 线程网格 GEMM

我们用 Python 模拟 GPU 线程网格分发（Grid & Threadgroup）并行计算 $256 \times 256$ 矩阵乘法的过程。

```python
import numpy as np
import time

def gpu_thread_kernel(row: int, col: int, K: int, A: np.ndarray, B: np.ndarray) -> float:
    """ 模拟单条 GPU Thread 执行的 MSL Kernel 指令 """
    acc = 0.0
    for k in range(K):
        acc += A[row, k] * B[k, col]
    return acc

def simulate_gpu_grid_execution(A: np.ndarray, B: np.ndarray, threadgroup_size: tuple = (16, 16)):
    """
    模拟 GPU 调度器将任务分发给 Grid 线程网格并行执行
    """
    M, K = A.shape
    K, N = B.shape
    C = np.zeros((M, N), dtype=np.float32)
    
    tg_y, tg_x = threadgroup_size
    num_tg_y = (M + tg_y - 1) // tg_y
    num_tg_x = (N + tg_x - 1) // tg_x
    
    print(f"=== GPU Compute Pipeline 调度模拟 ===")
    print(f"全局 Grid 尺寸: ({M}, {N}) 线程")
    print(f"Threadgroup 划分: ({tg_y}, {tg_x}) | 总共分发 {num_tg_y * num_tg_x} 个 Threadgroups")
    
    # 模拟多 Threadgroup 并行分发
    for gy in range(num_tg_y):
        for gx in range(num_tg_x):
            # 块内 16x16 线程并行
            for ty in range(tg_y):
                row = gy * tg_y + ty
                if row >= M: continue
                for tx in range(tg_x):
                    col = gx * tg_x + tx
                    if col >= N: continue
                    
                    # 线程并行计算
                    C[row, col] = gpu_thread_kernel(row, col, K, A, B)
                    
    return C

if __name__ == "__main__":
    np.random.seed(42)
    M_dim, K_dim, N_dim = 256, 256, 256
    A = np.random.normal(0, 1.0, size=(M_dim, K_dim)).astype(np.float32)
    B = np.random.normal(0, 1.0, size=(K_dim, N_dim)).astype(np.float32)
    
    t0 = time.perf_counter()
    C_gpu_sim = simulate_gpu_grid_execution(A, B, threadgroup_size=(16, 16))
    t1 = time.perf_counter()
    
    C_real = np.matmul(A, B)
    diff = np.max(np.abs(C_real - C_gpu_sim))
    
    print(f"GPU 网格模拟计算完成 | 数值最大偏差: {diff:.6e}")
```

---

## 5. 思考与课后练习

### 思考题 1：Threadgroup Shared Memory 缓存优化
在手写高性能 Metal / OpenCL 矩阵乘法 Shader 时，为了避免所有线程频繁访问全局显存 `A` 和 `B`：
* **思考**：如何利用 `threadgroup float tileA[16][16]`（共享内存）将 $A$ 和 $B$ 的子块协同加载进片上 SRAM？

### 思考题 2：GPU 与 NPU 的异构分工
在智能手机的异构计算中，为什么 CNN 图像前处理（如双线性插值 Resize、归一化）和后期 NMS 经常放在 CPU/GPU，而中间的大卷积 Backbone 优先送入 NPU？

---

> [!TIP]
> **本节小结**：
> 掌握 **TBDR 架构的 Tile SRAM 优势** 以及 **Thread / Threadgroup / Grid 三级并行模型**，是编写 Metal / Vulkan GPU Compute Shader 加速端侧算子的核心基础。
