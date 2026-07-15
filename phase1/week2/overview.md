# Week 2 Overview: Transformer 架构“拆解”

本阶段的目标是将复杂的《Attention is All You Need》架构图拆解为一个个可执行的 Python 组件。我们将跳过繁琐的数学推导，直接从工程师的视角观察这些组件如何处理数据流。

## 本周目标
1. **数值稳定性**：掌握 Softmax 的工程实现技巧，避免内存溢出与精度丢弃。
2. **注意力机制**：手写 Multi-Head Attention，深入理解 Q, K, V 的物理内涵。
3. **层归一化**：掌握 LayerNorm 在保持模型输出稳定性中的关键作用。
4. **整体组装**：将各组件拼装成一个完整的 Transformer Block，并计算其参数量。

## 每日学习路径
- [Day 8: Softmax 与数值稳定性](day8.md)
- [Day 9: 多头注意力 (MHA) 数学实现](day9.md)
- [Day 10: LayerNorm 归一化逻辑](day10.md)
- [Day 11: MLP 层与 GELU 激活函数](day11.md)
- [Day 12: 位编码 (Positional Encoding) 原理](day12.md)
- [Day 13: 组装你的第一个 Transformer Block](day13.md)
- [Day 14: 纸面复盘：大模型参数量估算](day14.md)

---
**本周产出**：一套手写的 Transformer 核心组件库，不依赖任何第三方 AI 框架。
