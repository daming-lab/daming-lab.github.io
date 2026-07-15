# Day 19: 核采样 (Top-P) 与多样性控制

## 今日目标
让模型的输出更有“灵性”，而非千篇一律的确定性结果。

## 详细任务

### 1. 采样算法 (Sampling) (45 min)
- **Top-K**：取概率最高的前 K 个 Token 再进行重分布。
- **Top-P (Nucleus)**：取累计概率超过阈值 P 的最小 Token 集合。

### 2. 温度调节 (Temperature) (45 min)
- **任务**：理解 `logits / Temp` 后的 Softmax 变化（冷色调更确定，暖色调更随机）。
- **实验**：分别设置 $T=0.1$ 和 $T=2.0$，观察同一个 Logits 分布经 Softmax 后的尖锐程度。

### 3. 实战练习 (60 min)
- **任务**：实现 `sample_top_p(logits, p=0.9)`。
    - 排序 Logits。
    - 计算累计平方和 (Cumulative Sum)。
    - 根据阈值 P 截断，并在剩余 Token 中进行按权重随机采样 (`np.random.choice`)。

## 推荐阅读
- [A Visual Guide to Samplers](https://simonwillison.net/2023/Jun/8/gpt-4-api-sampling/)

---
> [!NOTE]
> 记录下采样对性能的影响。你会发现相比庞大的张量计算，这部分 CPU 逻辑运算的耗时几乎可以忽略不计。
