# Day 27: 量化感感知训练 (QAT) 概念

## 今日目标
理解如何在训练阶段让模型“学会”适应量化噪音。

## 详细任务

### 1. Fake Quantization (45 min)
- **原理**：在前向传播时引入量化噪音（$\text{DeQuant}(\text{Quant}(x))$），但梯度更新仍使用高精度。
- **任务**：画出 QAT 的计算草图，区分训练流与推理流。

### 2. 直通估计器 (Straight-Through Estimator, STE) (45 min)
- **难点**：`round` 函数不可导。
- **技巧**：理解为什么在反向传播时将 `round` 的导数看作 1。

### 3. 实战练习 (60 min)
- **任务**：在 NumPy 中模拟一个简单的 QAT 步骤：
    - 对一个权重添加量化噪音。
    - 计算梯度（基于原高精度权重）。
    - 观察在噪音干扰下，权重更新的方向。

## 推荐阅读
- [Quantization and Training of Neural Networks](https://arxiv.org/abs/1712.05877)

---
> [!IMPORTANT]
> 虽然 QAT 精度最高，但其算力成本巨大。端侧开发者大多数时候是在通过 PTQ (Post-Training Quantization) 来解决战斗。
