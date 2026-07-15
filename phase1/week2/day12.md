# Day 12: 位编码 (Positional Encoding) 原理

## 今日目标
理解 Transformer 如何在不使用循环的情况下捕获文本顺序。

## 详细任务

### 1. 为什么需要位置编码? (30 min)
- **并行化代价**：Attention 对输入顺序不敏感。
- **方案**：将位置信息（Index）叠加到词 Embedding 上。

### 2. 正余弦编码 (Sinusoidal Encoding) (60 min)
- **公式实现**：对偶数维和奇数维分别应用 `sin` 和 `cos`。
- **任务**：编写函数生成长 100 词、维度 512 的位置编码矩阵。

### 3. 实战练习 (60 min)
- **可视化分析**：
    - 使用 `plt.pcolormesh` 绘制生成的编码矩阵。
    - 观察不同的维度如何呈现周期性的波形。
- **深度思考**：为什么不直接传入 1, 2, 3 ... 序列號？（考虑数值大小对梯度的影响）。

## 推荐阅读
- [Mastering Positional Encoding](https://machinelearningmastery.com/a-gentle-introduction-to-positional-encoding-in-transformer-models-part-1/)

---
> [!IMPORTANT]
> 位置编码让模型能够理解“我是第一个词”，这是处理长文本逻辑的基石。
