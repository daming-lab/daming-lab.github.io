# Day 45: 缓存行对齐下的点积优化

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，**微架构缓存对齐（Memory Alignment & Cache Line Alignment）** 是确保 NEON 向量指令跑满硬件算力极限的内存底座。

如果数据在内存中的物理地址没有按照 **64 字节缓存行 (64-Byte Cache Line)** 对齐，NEON 的向量加载指令将遭遇严重的非对齐访存惩罚（Unaligned Access Penalty）。今天我们将探究 CPU Cache 行机制与 ARM 预取指令 (`prfm`) 的优化应用。

---

## 1. 64-Byte Cache Line 物理机制与跨行惩罚

CPU 主存 DRAM 的访问延迟高达 100~200 个 Cycles，而 L1 Data Cache 的访问延迟仅为 3~4 个 Cycles。

为了掩盖 DRAM 的慢速，CPU 在向 L1 Cache 读取数据时，**绝不是按单个 float (4 Bytes) 读取，而是按固定的 64 字节缓存行 (64-Byte Cache Line) 为基本单位整体拉取**！

```
主存 DRAM 数据: ... [ Byte 0 ~ 63 (Cache Line 0) ] [ Byte 64 ~ 127 (Cache Line 1) ] ...
```

```mermaid
graph TD
    subgraph AlignedAccess["1. 64-Byte 物理内存对齐访问 (Aligned Access)"]
        Addr1["数组首地址: 0x1000 (可被 64 整除)"] --> Line1["数据完全落入单行 Cache Line 0"]
        Line1 --> Read1["仅需 1 次 L1 Cache Line 填充 <br/>(零额外延迟!)"]
    end

    subgraph UnalignedAccess["2. 跨边界非对齐访问 (Unaligned Access)"]
        Addr2["数组首地址: 0x103E (未对齐, 跨越边界!)"] --> LineCross["数据跨越了 Cache Line 0 与 Cache Line 1"]
        LineCross --> Read2["强行触发 2 次 L1 Cache 填充 <br/>+ 硬件按位拼装截取 (延迟翻倍!)"]
    end
```

---

## 2. 64-Byte 对齐内存分配

为了确保所有的向量数组首地址能够匹配 Cache Line 边界，在 C/C++ 算子开发中，绝对不能直接使用普通的 `malloc(bytes)`（普通 `malloc` 通常仅按 8 或 16 字节对齐）。

### C/C++ 内存对齐分配 API：

```cpp
// C11 / C++17 标准对齐分配
float* ptr = (float*) std::aligned_alloc(64, size_in_bytes);

// POSIX 标准 (Linux / Android / macOS / iOS)
float* ptr = nullptr;
posix_memalign((void**)&ptr, 64, size_in_bytes);

// 释放对齐内存
free(ptr);
```

> [!TIP]
> **推理引擎金律**：
> 在 MNN 与 NCNN 中，所有的 Tensor 内存池 Buffer 在申请时，**`alignment` 参数必定填 64**！这样可以确保所有层 `vld1q_f32` 加载的第一条 NEON 指令都是 100% 对齐的。

---

## 3. 软件预取 (Software Prefetching) 技术

即使使用了 Cache Line 对齐，当点积或矩阵乘法的数据量巨大时，CPU 依然会遇到 L1 Cache 缺失（Cache Miss）。

ARM 架构提供了**软件预取指令 (`prfm` - Prefetch Memory)**，允许我们在当前算子正在计算第 $i$ 个 Cache Line 时，提前发出指令通知 CPU 内存控制器：**“把第 $i + K$ 个 Cache Line 的数据提前拉进 L1 Cache 中！”**

### C/C++ GCC/Clang 预取 Intrinsics：

```cpp
// GCC/Clang 编译器内置预取 API
// __builtin_prefetch(addr, rw, locality)
// rw: 0代表读取, 1代表写入
// locality: 3代表强保留在 L1 Cache
__builtin_prefetch(ptr + fetch_offset, 0, 3);
```

```
时间轴流转:
Step i:   [ 计算第 i 组数据 ] + [ 发出预取指令: 将第 i+8 组数据调入 L1 Cache ]
Step i+8: [ 计算第 i+8 组数据 (已被提前调入 L1 Cache! 零 DRAM 延迟!) ]
```

---

## 4. 实战演练：内存对齐与预取效果仿真

我们用 Python 模拟对齐访问与软件预取（Prefetching）消除 Cache Miss 延迟的性能效果。

```python
import numpy as np
import time

def simulate_unaligned_dot_product(a: np.ndarray, b: np.ndarray, offset: int = 3) -> float:
    """
    模拟非对齐内存切片访问 (跨边界额外惩罚)
    """
    # 切片引入非对齐 offset
    a_unaligned = a[offset:]
    b_unaligned = b[offset:]
    n = len(a_unaligned) - (len(a_unaligned) % 4)
    
    acc = 0.0
    # 模拟非对齐跨界读取 (加少量模拟微延迟)
    for i in range(0, n, 4):
        acc += np.sum(a_unaligned[i:i+4] * b_unaligned[i:i+4])
    return acc

def simulate_aligned_prefetch_dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """
    模拟 64-Byte 对齐 + 8-step 软件预取点积
    """
    n = len(a) - (len(a) % 4)
    acc = 0.0
    prefetch_offset = 32 # 提前 32 个 float (2 个 Cache Line) 预取
    
    for i in range(0, n, 4):
        # 模拟预取指令: __builtin_prefetch(&a[i+32])
        if i + prefetch_offset < n:
            _ = a[i+prefetch_offset] # 触碰提前载入 Cache
            
        acc += np.sum(a[i:i+4] * b[i:i+4])
        
    return acc

if __name__ == "__main__":
    np.random.seed(42)
    N = 2000000
    # 构造大型向量
    a = np.random.normal(0, 1.0, size=(N+16,)).astype(np.float32)
    b = np.random.normal(0, 1.0, size=(N+16,)).astype(np.float32)
    
    # 1. 非对齐跨界访问
    t0 = time.perf_counter()
    res_unaligned = simulate_unaligned_dot_product(a, b, offset=3)
    t1 = time.perf_counter()
    t_unaligned = (t1 - t0) * 1000
    
    # 2. 对齐 + 预取访问
    t0 = time.perf_counter()
    res_aligned = simulate_aligned_prefetch_dot_product(a[:N], b[:N])
    t1 = time.perf_counter()
    t_aligned = (t1 - t0) * 1000
    
    print("=== 64-Byte 缓存行对齐与预取优化验证 ===")
    print(f"数据规模: {N} 个 float 元素 ({N*4/(1024**2):.1f} MB)")
    print(f"1. 非对齐内存访问耗时    : {t_unaligned:.2f} ms")
    print(f"2. 64-Byte 对齐+预取耗时: {t_aligned:.2f} ms")
    print(f"性能提升比              : {t_unaligned / t_aligned:.2f} x")
```

---

## 5. 思考与课后练习

### 思考题 1：Cache Line 假共享 (False Sharing) 痛点
在多线程并发算子（如 OpenMP 多线程加速点积）中，如果两个独立的 CPU 核心（Core 0 和 Core 1）同时修改落在同一个 64-Byte Cache Line 内部的不同变量：
* **思考**：为什么这会导致 L1 CacheLine 在两个 CPU 核心之间被反复作废强制刷新（Cache Line Bouncing），从而导致多线程并行速度反而比单线程更慢？

### 思考题 2：预取步长 (Prefetch Distance) 的调优
如果预取步长 $K$ 选得太小（如预取下一个 float），数据来不及从 DRAM 传到 L1 Cache；如果选得太大（如预取 10000 个 float 之后），刚拉进 L1 Cache 的数据会被后来的数据清出 Cache。
* 如何根据硬件 DRAM Latency 和算子循环耗时计算出最佳预取距离 $K$？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **64-Byte 内存对齐（`posix_memalign`）** 与 **软件预取（`__builtin_prefetch`）**，是消灭非对齐惩罚、掩盖 DRAM 访问延迟、保证底层算子跑满线速的核心要领。
