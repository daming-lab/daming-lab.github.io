# Day 46: 矩阵乘法之分块 (Tiling) 策略

## 今日目标
在模型巨大的情况下，通过数据分块保持高 Cache 命中率。

## 详细任务

### 1. L1/L2 Cache 容量限制 (45 min)
- **发现问题**：如果矩阵太大，读到矩阵尾部时，前面的数据已从缓存中踢出。
- **任务**：查看你对应 CPU（如 Apple M1/M2）的 L1/L2 Cache 大小。

### 2. Tiling (分块) 深度剖析 (60 min)
- **原理**：将大矩阵切分为小块（如 4x4 或 8x8），使其能完整放入 L1。
- **任务**：画出 6 层嵌套循环的矩阵乘法逻辑（分块版）。

### 3. 实战练习 (60 min)
- **任务**：逻辑模拟。
    - 假设 L1 Cache 只能存 64 个 Float。
    - 计算两组 12x12 矩阵相乘时，如果不分块，访存次数是多少？如果分块为 4x4，访存次数又是多少？
- **思考**：推理引擎如何自动确定最佳块大小？

## 推荐阅读
- [Matrix Multiplication Optimization by Tiling](https://en.wikipedia.org/wiki/Blocked_matrix_information)

---
> [!IMPORTANT]
> 记录下分块后的访存节省倍数。这是现代 BLAS 库（如 OpenBLAS, MKL）能比新手手写代码快万倍的关键武器。
