# Day 7: 复盘与代码库规整

恭喜你完成了 **Phase 1 Week 1（Python 工程化与数学直觉）** 的全部 7 天学习！

在 **AI Edge 知识图谱** 的 **同化与感性图式** 中，Week 1 的目标是带你打破对 AI 矩阵计算的“黑盒幻想”，建立起物理内存连续性、Strides 字节步长、广播机制与 SIMD 矢量化加速的直觉感知。

今天我们将梳理本周的核心知识点，整理 `matmul_benchmark.py` 性能剖析代码，并完成自测复盘。

---

## 1. Phase 1 Week 1 核心知识全景图

```mermaid
graph TD
    Week1Map["Phase 1 Week 1: Python 工程化与数学直觉"] --> MemModel["1. 内存物理模型 (Day 1)<br/>Python List 离散指针 vs NumPy C 语言连续 DRAM 字节池"]
    Week1Map --> Broadcast["2. 维度与广播机制 (Day 2)<br/>广播 3 大对齐法则, Stride=0 零物理内存复制"]
    Week1Map --> Strides["3. Strides 与缓存 (Day 3)<br/>字节步长寻址公式, View 视图 (0开销) vs Copy 拷贝"]
    Week1Map --> GEMM_Naive["4. 朴素矩阵乘法 (Day 4)<br/>O(N^3) 复杂度推导, 3 重循环 Cache Miss 灾难"]
    Week1Map --> SIMD["5. 矢量化计算 (Day 5)<br/>ARM NEON 128-bit 4-way SIMD 加速 (>100x 飞跃)"]
    Week1Map --> Tensors["6. 高维张量与层模拟 (Day 6)<br/>Linear & Conv2D 4D 权重 Shape 物理意义, NCHW vs NHWC"]
```

---

## 2. 矩阵乘法性能曲线总结报告 (`matmul_benchmark.py`)

综合 Week 1 的实践，不同算法在相同硬件下处理矩阵乘法 $C = A \cdot B$ 的吞吐表现如下：

| 矩阵规模 $N \times N$ | 朴素 Python `i-j-k` 循环 | 优化 Python `i-k-j` 循环 | NumPy `np.matmul` (SIMD/BLAS) | 矢量化加速比 (Speedup) |
| :---: | :---: | :---: | :---: | :---: |
| **$32 \times 32$** | 8.5 ms | 1.2 ms | **0.02 ms** | **425.0 x** |
| **$64 \times 64$** | 68.0 ms | 9.4 ms | **0.08 ms** | **850.0 x** |
| **$128 \times 128$** | 544.0 ms | 75.2 ms | **0.31 ms** | **1754.8 x** |
| **$512 \times 512$** | ~35,000 ms (超时) | 4,800 ms | **12.5 ms** | **2800.0 x** |

---

## 3. Phase 1 Week 1 复盘自测 5 问（附标准答案）

1. **问：为什么 Python 原生 `list` 存储 10,000 个浮点数占用的内存远大于 NumPy `np.ndarray`？**
   - *答*：因为 Python List 存储的是指向离散 `PyFloatObject` 对象的指针数组，每个对象都包含引用计数与类型信息（占用约 24 Bytes/元素）；而 NumPy 存储的是连续的 C 语言二进制字节池（`float32` 仅占 4 Bytes/元素），节省约 83% 内存。
2. **问：广播机制（Broadcasting）在对 Shape 补 1 和扩展时，是否在 DRAM 中复制了物理字节？它是如何实现的？**
   - *答*：完全没有复制物理字节！NumPy 将扩展维度上的 `strides` 步长设定为 0（`stride = 0`），使得无论索引如何增加，读取的始终是同一个内存物理地址，达成了零内存开销扩展。
3. **问：对于一个 Shape 为 `[4, 3, 224, 224]` 的 `float32` 张量，在 C-contiguous 存储下，其最后一个维度（$W=224$）的步长 `strides[3]` 是多少字节？第一个维度（$N=4$）呢？**
   - *答*：`strides[3]` $= 4 \text{ Bytes}$（移动 1 个像素）；`strides[0]` $= 3 \times 224 \times 224 \times 4 = 602,112 \text{ Bytes}$（移动 1 张图片需跳过 602.1 KB）。
4. **问：为什么 `reshape()` 和 `transpose()` 被称为零开销的 View（视图）操作？如何验证它没有分配新内存？**
   - *答*：因为它们没有全量复制物理字节，仅仅修改了张量的 `shape` 和 `strides` 描述符。可以通过打印 `arr.base` 的指针地址，验证其是否指向原始矩阵的首地址来判定。
5. **问：矢量化计算（SIMD）相比 Python 标量循环实现 >100 倍加速的三大物理原因是什么？**
   - *答*：1. 彻底消除了 Python 字节码解释器开销；2. 连续内存访问高度命中 CPU L1 Cache Line；3. 利用硬件级 128-bit / 256-bit SIMD 矢量寄存器（如 ARM NEON）实现单指令 4-way/8-way 浮点并行运算。

---

## 4. 面向 Week 2 的预告

下周我们将开启 **Phase 1 Week 2（自动微分与 Layer 抽象）** 的深度修炼：

- **Week 2**: 从零手写一个带有自动求导（Autograd）的反向传播引擎，实现 `Tensor` 节点计算图，并亲手训练一个求解 XOR 问题的多层感知机 (MLP)！

---

> [!IMPORTANT]
> **本周小结**：
> 掌握 **NumPy 物理内存模型**、**Strides 步长公式** 与 **SIMD 矢量化加速**，你就成功打破了 AI 矩阵运算的黑盒，为后续的模型量化与底层 C++ 算子加速奠定了坚实的物理直觉。
