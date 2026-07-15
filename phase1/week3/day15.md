# Day 15: 贪婪搜索 (Greedy Search) 解码

## 今日目标
实现最基础的文本生成循环。

## 详细任务

### 1. 递归 vs 循环 (30 min)
- **自回归本质**：理解 $t$ 时刻的输出作为 $t+1$ 时刻的输入。
- **任务**：逻辑梳理，为什么推理流程不能一次性并行完成？

### 2. Argmax 的应用 (45 min)
- **任务**：编写 `greedy_decode(logits)`。
    - 输入：大模型最后一层输出的概率分布 (Batch, Vocab_Size)。
    - 输出：概率最高的 Token ID。

### 3. 实战练习 (60 min)
- **模拟生成循环**：
    - 给定一个 Dummy 启动词 `[101]` (代表 Start Token)。
    - 循环 10 次。
    - 每次调用你 Week 2 组装的 Transformer Block（注意此刻暂时不加缓存，逐次重算）。
- **思考**：当循环到第 10 次时，你的 Attention 在计算哪些部分？

## 推荐阅读
- [Decoding Strategies in LLMs](https://huggingface.co/blog/how-to-generate)

---
> [!NOTE]
> 记录下此时每次循环的耗时。你会发现随着 Token 增加，耗时在显著增长（$O(N^2)$ 复杂度）。
