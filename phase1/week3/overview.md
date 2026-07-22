# Week 3 Overview: LLM 核心组件与物理限制

本周我们将进入大语言模型（LLM）的底层解码世界。你将深入理解自回归生成原理，区分 Prefill 与 Decode 阶段的算力/访存瓶颈，掌握静态 KV Cache 预分配与内存指针复用，并手写 Top-P / Temperature 采样器与 TPS/TTFT Profiler。

## 本周目标
1. **自回归与瓶颈剖析**：理解 LLM 逐 Token 生成机制，推导 Prefill (Compute-Bound) 与 Decode (Memory-Bound) 的物理差异。
2. **KV Cache 物理分配**：掌握 KV Cache 内存推导公式，手写固定最大序列长度的指针环形 Buffer 零内存碎片复用。
3. **采样与多样性**：实现 Top-P (Nucleus) 累加截断与 Temperature 温度控制。
4. **性能基准评估**：编写高精度测量 TTFT（首字延迟）与 TPS（吞吐量）的性能打点 Profiler。

## 每日学习路径
- [Day 15: 自回归生成与 Greedy Search](day15.md)
- [Day 16: Prefill 阶段 vs Decode 阶段物理瓶颈](day16.md)
- [Day 17: KV Cache 物理原理与内存推导](day17.md)
- [Day 18: 静态 KV Cache 预分配与内存指针复用](day18.md)
- [Day 19: Top-P (Nucleus) & Temperature 采样算法](day19.md)
- [Day 20: 端侧 TPS 与 TTFT Profiler 实战](day20.md)
- [Day 21: 复盘：用 NumPy 搭建自回归生成器](day21.md)

---
**本周产出**：一套包含 KV Cache 预分配与性能 Profiler 的纯 NumPy 自回归 LLM 生成器。
