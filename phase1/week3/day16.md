# Day 16: Prefill 预填充与 Decode 解码阶段

## 今日目标
理解大模型推理的“两段式”生命周期。

## 详细任务

### 1. Prefill 阶段 (45 min)
- **任务**：并行处理输入 Prompt（如 100 个词）。
- **计算图分析**：理解此阶段是 **计算密集型** (Compute-bound)，GPU/NPU 跑得最欢。

### 2. Decode 阶段 (45 min)
- **任务**：逐个生成后续 Token。
- **瓶颈分析**：理解此阶段是 **访存密集型** (Memory-bound)，大部分时间在等权重从内存搬运到 Cache。

### 3. 实战练习 (60 min)
- **任务**：编写简单的计时脚本，分别记录处理 64 个 Token 的 Prompt 时间（一次性）和生成 64 个新 Token 的总时间。
- **深度实验**：观察两者的耗时比。为什么生成 1 个词的时间有时比处理整句 Prompt 还长？

## 推荐阅读
- [Analysis of Large Model Inference](https://arxiv.org/abs/2309.06180)

---
> [!IMPORTANT]
> 理解这两阶段的切换是进行端侧调优的核心。针对 Prefill 优化算子吞吐，针对 Decode 优化内存带宽。
