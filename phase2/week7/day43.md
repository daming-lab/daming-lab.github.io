# Day 43: ARM NEON 指令集 Intrinsics 入门

## 今日目标
理解 SIMD 在硬件上的实现，编写第一个硬件加速算子。

## 详细任务

### 1. 寄存器视角 (30 min)
- **概念**：理解 128-bit 寄存器如何存储 4 个 32-bit Float 数据。
- **任务**：阅读 ARM NEON 指令集常见的后缀定义（如 `vaddq_f32`）。

### 2. Intrinsics 基础编程 (60 min)
- **任务**：理解 `load`, `store` 与 `calculate` 三部曲。
- **实验**：给定两个长度为 4 的数组。
    - 运行原生 C++ `+` 法。
    - 使用 `vld1q_f32` 加载，`vaddq_f32` 相加。

### 3. 实战练习 (60 min)
- **任务**：实现 `vector_add_neon`。
    - 处理边界：如果数组长度不是 4 的倍数，剩下的几个该怎么处理？
- **思考**：为什么编译器自带的 `-O3` 往往无法达到手写 NEON 的极致性能？

## 推荐阅读
- [NEON Intrinsics Official Reference](https://developer.arm.com/architectures/instruction-sets/simd-isas/neon/intrinsics)

---
> [!TIP]
> 记录下你的第一行汇编或 Intrinsic。从这一刻起，你不仅仅是一个 Python 开发者，你是一个能和底层硬件直接对话的极客。
