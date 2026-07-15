# Day 8: Softmax 与数值稳定性

## 今日目标
理解指数运算的潜在风险，实现健壮的 `Softmax` 函数。

## 详细任务

### 1. 为什么不能直接 `exp(x)`？ (30 min)
- **数值溢出问题**：计算 $e^{100}$ 会导致 Float 溢出，得到 `inf`。
- **实验**：在 Python 中尝试 `np.exp([10, 100, 1000])` 观察结果。

### 2. 工程技巧：减去最大值 (45 min)
- **数学等价性**：理解 $\text{Softmax}(x) = \text{Softmax}(x - C)$ 的原理。
- **任务**：实现 `softmax_stable(x)`，在计算前减去 `np.max(x)`。

### 3. 实战练习 (60 min)
- **任务**：对比原生 Softmax 和 Stable Softmax。
    - 处理一个包含离群值（如 1000）的向量。
    - 验证 Stable 版是否仍能输出总和为 1 的概率分布。
- **思考**：在端侧 AI 开发（如使用 INT8/FP16）中，数值溢出带来的误差会如何被放大？

## 推荐阅读
- [Numerical Stability of Softmax](https://deepnotes.io/softmax-crossentropy)

---
> [!TIP]
> 记录下你的 `softmax_stable` 函数，它是你未来所有 AI 项目的基础工具。
