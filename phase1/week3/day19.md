# Day 19: 核采样 (Top-P) 与多样性控制

在移动端 AI 交互与端侧智能 Agent 场景中，纯粹的确定性输出（如 Day 15 的 Greedy Search）往往会让大模型的回答显的死板、重复，缺乏创造力。为了让模型拥有“灵性”与“多样性”，我们需要引入**概率采样（Sampling）**机制。

今天我们将深入研究 **Temperature（温度缩放）**、**Top-K 采样** 以及工业界最常用的 **Top-P (Nucleus/核) 采样** 的数学原理与代码实现。

---

## 1. 文本生成采样算法全景图

在 Softmax 将模型输出的 Logits 映射为概率向量后，选择下一个 Token 的策略可以分为两大流派：

```mermaid
graph TD
    DecodingStrategy["大模型解码策略 (Decoding Strategies)"]
    DecodingStrategy --> Deterministic["确定性解码 (Deterministic)"]
    DecodingStrategy --> Stochastic["随机性采样 (Stochastic)"]

    Deterministic --> Greedy["Greedy Search ( Argmax )<br/>选取概率最大的 1 个 Token"]
    Deterministic --> Beam["Beam Search<br/>维护 Top-B 路径树 (端侧显存消耗大)"]

    Stochastic --> Temp["Temperature 缩放<br/>控制概率分布平坦度"]
    Temp --> TopK["Top-K 采样<br/>截断概率最高的固定 K 个 Token"]
    Temp --> TopP["Top-P (Nucleus) 采样<br/>自适应截断累计概率达到 P 的集合"]
```

---

## 2. 核心数学原理与公式推导

### 2.1 Temperature (温度缩放) 的物理内涵

Temperature 的概念源自热力学中的玻尔兹曼分布（Boltzmann Distribution）。在计算 Softmax 之前，将原始 Logits 向量 $z$ 除以温度标量 $T > 0$：

$$p_i = \text{Softmax}\left(\frac{z_i}{T}\right) = \frac{e^{z_i / T}}{\sum_{j=1}^{V} e^{z_j / T}}$$

```
Logits 分布变化分析：
 极低温度 T = 0.1             标准温度 T = 1.0             极高温度 T = 2.0
(概率高度集中，趋近 Greedy)     (模型原始概率分布)           (概率趋于均匀分布)
    |                          |                           |      |   |
    |                          |  |                        |  |   |   |
  --+---------                --+--+----                 --+--+---+---+---
```

- **当 $T \to 0$**：所有 Logits 被无限放大，最大值占绝对统治地位，Softmax 输出趋近于 One-Hot 向量，**完全退化为 Greedy Search**。
- **当 $T = 1.0$**：保留模型原始训练的概率密度分布。
- **当 $T \to \infty$**：所有 $z_i / T \to 0$，Softmax 输出趋近于均匀分布（Uniform Distribution），采样结果彻底变为无意义的随机乱码。

---

### 2.2 Top-K 采样机制

在采样前，强行将概率排在 $K$ 名之后的候选 Token 过滤掉：

1. 寻找 Logits 最高的前 $K$ 个元素，记为集合 $V^{(k)}$。
2. 将不在 $V^{(k)}$ 中的所有其他 Logits 设为 $-\infty$（这样经 Softmax 后概率直接变为 $0$）。
3. 对剩余 $K$ 个 Token 的概率重新归一化（Re-normalize），并按概率进行加权随机采样。

> **Top-K 的局限性**：$K$ 是硬编码固定的。
> - 在分布非常平坦时（模型不确定该选哪个），$K=10$ 显得太小，截断了有价值的候选词。
> - 在分布极度集中时（答案非常明确，如“猫喜欢吃_”），$K=10$ 又显得太大，保留了垃圾 Token，增加了幻觉风险。

---

### 2.3 Top-P (Nucleus / 核) 采样机制

为了解决 Top-K 无法自适应概率分布形态的问题，**Top-P 采样**（由 Holtzman 等人于 2019 年提出）采用了**动态累积概率截断**：

1. 将所有 Token 按 Logits/概率从大到小降序排列：$z_{(1)} \ge z_{(2)} \ge \dots \ge z_{(V)}$。
2. 计算 Softmax 后的累积概率分布 (Cumulative Probabilities)：
   $$C_k = \sum_{i=1}^{k} P(x_{(i)} \mid x_{<t})$$
3. 找到满足 $C_k \ge p$ 的**最小截断位置 $k$**，构成动态候选词核集合 $V^{(p)} = \{x_{(1)}, x_{(2)}, \dots, x_{(k)}\}$。
4. 将 $V^{(p)}$ 之外的 Logits 设为 $-\infty$，重新归一化后采样。

```
顶峰分布 (置信度高)                        平坦分布 (不确定度高)
| 概率                                     | 概率
| [P=0.9 处仅需 2 个词]                     | [P=0.9 处需要 8 个词]
| *                                        |
| *                                        | *  *  *
| *  *                                     | *  *  *  *  *  *  *  *
+---------                                +-------------------------
```
> **Top-P 的自适应优势**：在置信度高时候选核自动收缩（包含少量词），在置信度低时候选核自动扩展（包含大量词）。

---

## 3. 端侧 AI 部署考量：CPU/NPU 采样开销

在手机或端侧边缘设备部署时，采样算子经常是容易被忽略的延迟隐患：

1. **Host-Device 频繁同步开销**：如果 Transformer 在 NPU/GPU 上运行，而 Top-P 采样（涉及 Sort 和 Choice）运行在 CPU 上，每次预测都需要把大张量 Logits `[1, VocabSize]`（如 128KB~512KB）从 NPU 显存搬运回 CPU 内存，触发**PCIe / 系统总线同步等待（Host-Device Sync Delay）**。
2. **算子融合优化**：在生产级端侧引擎（如 llama.cpp、MNN）中，温度缩放、Top-K 截断、Top-P 累加被深度融合成一个极简的底层 C++/NEON 算子直接在显存内完成，仅将选中的单个 Token ID 传回 CPU。

---

## 4. 实战演练与统一采样代码

我们手写一个包含 **Temperature + Top-K + Top-P** 的工业级统一采样函数。

```python
import numpy as np

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    max_val = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - max_val)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def sample_top_k_top_p(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0
) -> int:
    """
    统一 Sampling 函数 (包含 Temperature, Top-K, Top-P)
    logits: 1D 数组 [VocabSize]
    """
    logits = logits.astype(np.float64) # 提升采样精度
    
    # 1. 检查 Temperature
    if temperature <= 1e-5:
        # 退化为 Greedy Search
        return int(np.argmax(logits))
    
    # 应用 Temperature 缩放
    logits = logits / temperature
    
    # 2. 应用 Top-K 截断
    if top_k > 0 and top_k < len(logits):
        # 找到第 K 大的值作为阈值
        indices_to_remove = logits < np.partition(logits, -top_k)[-top_k]
        logits[indices_to_remove] = -np.inf

    # 3. 计算 Softmax 概率
    probs = softmax(logits)
    
    # 4. 应用 Top-P (Nucleus) 截断
    if top_p < 1.0:
        # 按概率降序排列
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        
        # 计算累积概率
        cumulative_probs = np.cumsum(sorted_probs)
        
        # 寻找累积概率超过 top_p 的位置
        # 将累计概率 > top_p 的后续位置设为 True (注意: 要保留刚超过 top_p 的那第一个 Token)
        sorted_indices_to_remove = cumulative_probs > top_p
        # 将掩码向后平移一位，确保至少包含第一个超过阈值的词
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].copy()
        sorted_indices_to_remove[0] = False
        
        # 恢复原始索引位置并置为 0 概率
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0.0
        
        # 重新归一化 (Re-normalize)
        prob_sum = np.sum(probs)
        if prob_sum > 0:
            probs = probs / prob_sum
        else:
            # 万一全被清零 (极罕见), 退化为均匀采样
            probs = np.ones_like(probs) / len(probs)
            
    # 5. 加权随机采样 (Multinomial Sampling)
    next_token_id = np.random.choice(len(probs), p=probs)
    return int(next_token_id)


# --- 测试实验 ---
if __name__ == "__main__":
    np.random.seed(42)
    vocab_size = 10
    
    # 模拟生成一个 Logits 向量
    dummy_logits = np.array([2.0, 1.5, 5.0, 0.2, 0.1, -1.0, 4.8, 0.0, 0.5, 0.3])
    tokens = [f"Token_{i}" for i in range(vocab_size)]
    
    print("=== 原始最高概率 Token ===")
    print(f"Argmax (Greedy): Token_{np.argmax(dummy_logits)} (Value: {np.max(dummy_logits)})")

    print("\n=== 采样实验对比 (运行 1000 次统计概率分布) ===")
    
    # 实验 A: 高温度 T=1.5, Top-P=1.0
    samples_high_t = [sample_top_k_top_p(dummy_logits.copy(), temperature=1.5) for _ in range(1000)]
    counts_high_t = np.bincount(samples_high_t, minlength=vocab_size)
    print(f"1. High Temperature (T=1.5): {dict(zip(tokens, counts_high_t))}")
    
    # 实验 B: 低温度 T=0.2, Top-P=1.0
    samples_low_t = [sample_top_k_top_p(dummy_logits.copy(), temperature=0.2) for _ in range(1000)]
    counts_low_t = np.bincount(samples_low_t, minlength=vocab_size)
    print(f"2. Low Temperature  (T=0.2): {dict(zip(tokens, counts_low_t))}")

    # 实验 C: 标准温度 T=1.0 + Top-P=0.7 截断
    samples_top_p = [sample_top_k_top_p(dummy_logits.copy(), temperature=1.0, top_p=0.7) for _ in range(1000)]
    counts_top_p = np.bincount(samples_top_p, minlength=vocab_size)
    print(f"3. Top-P (P=0.7, T=1.0)     : {dict(zip(tokens, counts_top_p))}")

    print("\n[观察结果]: Top-P=0.7 将采样范围严格锁定在了概率最高的少数极高权重 Token 内！")
```

---

## 5. 思考与课后练习

### 思考题 1：Min-P 采样的理论优越性
近年来业界提出了 **Min-P 采样** 替代 Top-P。Min-P 的逻辑是：计算最高概率 $p_{\text{max}}$，动态过滤掉所有概率小于 $p_{\text{min}} = p_{\text{max}} \times \text{scale}$ (如 scale=0.05) 的 Token。
* 思考：相较于 Top-P，为什么 Min-P 在处理大词表（Vocab 128k）时更能有效防止“误杀”高概率候选词？

### 思考题 2：惩罚项 (Presence & Frequency Penalty)
请尝试在上述 `sample_top_k_top_p` 前增加 **Presence Penalty**（只要出现过就扣减固定 Logit）与 **Frequency Penalty**（根据出现次数成正比扣减 Logit）的逻辑。

---

> [!NOTE]
> **本节小结**：
> 采样算法是决定大模型输出风格的“调音师”。在端侧部署中，合理设置 $T$ 与 Top-P，不仅能显著提升生成质量，更能避免生成极低概率单词引发的幻觉与逻辑崩塌。
