# Day 5: 优化：矢量化计算 (Vectorization)

## 今日目标
理解 SIMD (单指令多数据) 并学会使用 NumPy 性能上限。

## 详细任务

### 1. 矢量化概念 (45 min)
- **SIMD 引入**：理解 CPU 如何在一个指令周期内处理多个 Float 数。
- **概念对比**：循环 (Sequential) vs 矢量 (Batch/Simultaneous)。

### 2. NumPy 的加速机制 (60 min)
- **BLAS 链接**：理解 NumPy 底层是如何调用高性能库 (OpenBLAS/MKL) 的。
- **任务**：使用 `np.dot` 或 `@` 重新测试 Day 4 的矩阵规模。

### 3. 实战练习 (60 min)
- **性能对冲**：
    - 对比 `matmul_naive` 和 `np.matmul` 的耗时。
    - 计算两者的“加速比” (Speedup Ratio)。
- **极客挑战**：在大矩阵计算期间，使用 `top` 或 `htop` 查看 CPU 逻辑核的负载。

## 推荐阅读
- [SIMD 形象概念图解 (Crash Course)](https://johnnysswlab.com/crash-course-introduction-to-parallelism-simd-parallelism/) (推荐：最新有效链接)
- [Arm: SIMD 简介](https://developer.arm.com/documentation/102467/0201/Introduction-to-SIMD) (Mac 用户推荐：针对 Arm 架构)
- [Algorithmica: SIMD 并行计算](https://en.algorithmica.org/hpc/simd/) (硬核推荐：HPC 入门经典)
- [Wikipedia: SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) (备选：参考术语定义)

---
> [!TIP]
> 记录下加速比，如果结果是 100x ~ 1000x，那是正常的，这正是底层语言对高层语言的碾压。
