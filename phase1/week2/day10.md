# Day 10: Layer Normalization 归一化逻辑

## 今日目标
掌握层归一化 (LayerNorm) 的数学原理及其在端侧实现中的意义。

## 详细任务

### 1. LayerNorm vs BatchNorm (45 min)
- **差异分析**：
    - BatchNorm：对 Batch 内所有样本求均值（在 NLP 变长序列中表现差）。
    - LayerNorm：对单个样本内的所有特征求均值（更适合序列数据）。
- **数学公式**：$y = \frac{x - E[x]}{\sqrt{Var[x] + \epsilon}} \times \gamma + \beta$。

### 2. 实现简易 LayerNorm (60 min)
- **任务**：手写 `layer_norm(x, gamma, beta)`。
- **注意**：需要在最后一个维度上计算均值和标准差。

### 3. 实战练习 (60 min)
- **任务**：观察归一化前后的数值分布。
    - 生成一个随机正态分布张量，乘以 10 加上偏移量。
    - 运行你的 `layer_norm`。
    - 通过 `plt.hist` 可视化结果，验证均值是否趋向 0，方差是否趋向 1。

## 推荐阅读
- [Layer Normalization Paper](https://arxiv.org/abs/1607.06450)

---
> [!NOTE]
> 在模型量化过程中，LayerNorm 层通常会保留高精度（如 FP32），因为它决定了后面激活值的分布范围。
