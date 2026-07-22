# Week 4 Overview: 量化基础与数值模拟

本周我们将进入模型压缩最核心的阵地：量化。你将学习如何通过数学变换，将占用巨大的 FP32 浮点转换为更轻量的 INT8/INT4 定点数，理解浮点 IEEE 754 物理结构、对称与非对称量化、TensorRT KL 散度校准及 QAT 伪量化。

## 本周目标
1. **数值存储结构**：掌握 IEEE 754 符号、指数、尾数物理分布及 INT8 补码结构。
2. **量化算法**：手写对称 ($Z=0$) 与非对称量化算法，推导 Scale 与 Zero-Point 公式。
3. **校准与伪量化**：学习 TensorRT KL 散度直方图校准 4 步法及 QAT / STE 导数透传。
4. **完整组件开发**：手写可配置的 `TensorQuantizer` 类。

## 每日学习路径
- [Day 22: FP32/FP16/BF16/INT8 存储与定点数物理结构](day22.md)
- [Day 23: 对称与非对称量化算法](day23.md)
- [Day 24: TensorRT KL 散度与直方图校准原理](day24.md)
- [Day 25: 权重量化 vs 激活量化](day25.md)
- [Day 26: 饱和与非饱和量化](day26.md)
- [Day 27: 量化感知训练 (QAT) 与 STE 伪量化](day27.md)
- [Day 28: 复盘：手写一个完整 TensorQuantizer 类](day28.md)

---
**本周产出**：一套包含对称/非对称、截断与直方图校准功能的 `TensorQuantizer` 类。
