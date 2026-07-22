# Week 2 Overview: 自动微分与 Layer 抽象

本周我们将跳出框架瓶颈，手写一个轻量级的自动求导（Autograd）引擎，推导矩阵乘法反向传播，实现激活函数与 Softmax 数值稳定性，并组装出一个完备的多层感知机 (MLP) 训练收敛系统。

## 本周目标
1. **自动求导机制**：基于拓扑排序手写标量与张量级 Autograd 引擎，推导矩阵梯度 $\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} \cdot B^T$。
2. **数值稳定性**：掌握 Softmax 的减最大值防溢出技巧及交叉熵损失极简梯度 $p_i - y_i$。
3. **层级抽象与优化**：手写 Linear 层与激活函数，理解 SGD 动量与 AdamW 矩估算与 Weight Decay。
4. **整体组装**：纯 NumPy 跑通 XOR 非线性分类收敛。

## 每日学习路径
- [Day 8: 计算图与标量自动求导](day8.md)
- [Day 9: 张量级自动求导与矩阵导数](day9.md)
- [Day 10: 激活函数 (ReLU / Sigmoid / GELU) 及其导数](day10.md)
- [Day 11: 全连接层 (Linear Layer) 手写与前反向传播](day11.md)
- [Day 12: 损失函数与 Softmax 数值稳定性](day12.md)
- [Day 13: 优化器 (SGD / AdamW) 算法物理本质](day13.md)
- [Day 14: 复盘：手写 MLP 训练与 XOR 求解](day14.md)

---
**本周产出**：一个基于 pure Python/NumPy 的标量/张量 Autograd 自动求导与 MLP 训练收敛引擎。
