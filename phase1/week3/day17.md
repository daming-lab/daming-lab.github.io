# Day 17: KV Cache 理论推演

## 今日目标
理解 KV Cache 是如何将 $O(N^2)$ 的复杂度转化为 $O(N)$ 的。

## 详细任务

### 1. 冗余计算分析 (30 min)
- **发现问题**：在逐 Token 生成中，每次Attention 都要重新计算历史 Token 的 Q, K, V 投影。
- **核心逻辑**：历史 Token 的 K, V 投影是不随当前生成而改变的，可以缓存！

### 2. 空间换时间的代价 (45 min)
- **显存估算**：学习计算 KV Cache 占用的显存大小。
    - 公式：$2 \times \text{layers} \times \text{seq\_len} \times \text{heads} \times \text{head\_dim} \times \text{bytes\_per\_param}$。
- **任务**：手算 Llama-7B 模型生成到 1024 长度时，KV Cache 会吃掉多少 GB 显存。

### 3. 实战练习 (60 min)
- **任务**：画出 KV Cache 在推理过程中的内存移动示意图。
    - 对比无缓存推理（全量重算）与有缓存推理（增量计算）的注意力图 (Attention Mask) 的异同。
- **思考**：为什么不能缓存 Q (Query) 向量？

## 推荐阅读
- [Mastering KV Cache for Efficient Inference](https://medium.com/@joel_3b/kv-cache-transformer-inference-4b7f79c3b88a)

---
> [!IMPORTANT]
> 记录下显存估算的结果。在端侧大模型部署中，KV Cache 往往是限制“上下文长度”的第一元凶。
