# Day 48: GPU 并行模型 (Metal/Vulkan) 基础

## 今日目标
走出 CPU 串行思维，理解 GPU 大规模并行的“核”逻辑。

## 详细任务

### 1. GPU 架构：从 Core 到 Warp (45 min)
- **概念**：理解 SIMT (Single Instruction Multiple Threads) 与 SIMD 的差异。
- **任务**：查看 Metal 或 Vulkan 的计算单元分发模式。

### 2. Shader 脚本入门 (60 min)
- **任务**：理解 Kernel 函数的输入输出。
    - 输入：`device float*` 缓冲区。
    - 指引：`thread_index` (当前线程 ID)。
- **任务**：阅读一段简单的 GPU 加法 Shader 代码。

### 3. 实战练习 (60 min)
- **任务**：逻辑模拟。
    - 想象你要用 GPU 计算一个大矩阵。
    - 你会如何将任务拆分给 2048 个线程并发？
    - 会存在竞态条件吗？你会如何同步数据？

---
> [!IMPORTANT]
> 记录下你对“异构计算”的直觉。理解了 GPU 通道，你就能编写出能发挥端侧最高算力的程序。
