# Day 15: 贪婪搜索 (Greedy Search) 解码

在 AI Edge 的认知图式体系中，从“静态模型”迈向“动态自回归推理”是建立**感知与表示图式**的核心一步。在前两周中，我们手写了 Transformer 的核心组件（Softmax、Attention、LayerNorm、MLP）。今天，我们将用这些组件构建大语言模型（LLM）最基础的文本生成机制——**贪婪搜索 (Greedy Search) 解码循环**。

---

## 1. 核心数学背景与自回归 (Autoregressive) 本质

大语言模型本质上是一个**概率条件分布估计器**。给定前文 Token 序列 $x_{<t} = (x_1, x_2, \dots, x_{t-1})$，模型预测下一个 Token $x_t$ 的概率分布：

$$P(x_t \mid x_{<t}) = \text{Softmax}(\text{Transformer}(x_{<t}))$$

生成完整文本序列 $x_{1:T}$ 的联合概率为逐词条件概率的乘积：

$$P(x_{1:T}) = \prod_{t=1}^{T} P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

### 1.1 贪婪搜索的定义

**贪婪搜索 (Greedy Search)** 采取局部最优策略：在每个时间步 $t$，直接选择当前预测概率最高（Logit 值最大）的 Token 作为输出：

$$\hat{x}_t = \arg\max_{v \in V} P(x_t = v \mid x_{<t}) = \arg\max_{v \in V} \text{logits}_t[v]$$

其中 $V$ 代表词表大小（Vocab Size，如 32000 或 128000）。

---

## 2. 自回归循环的数据流转物理图景

与图像分类（CNN 输入一张图片直接输出类别）或预处理阶段不同，自回归解码具有严格的**时间先后串行依赖（Sequential Dependency）**：

```mermaid
graph LR
    subgraph Iteration1["时间步 t=1"]
        Input1["Prompt: '苹果'"] --> Model1["Transformer Block"]
        Model1 --> Logits1["Logits [1, Vocab]"]
        Logits1 --> Argmax1["Argmax"]
        Argmax1 --> Token1["预测 Token: '是'"]
    end

    subgraph Iteration2["时间步 t=2"]
        Token1 -.-> Concatenation["拼接输入: '苹果是'"]
        Concatenation --> Model2["Transformer Block"]
        Model2 --> Logits2["Logits [1, Vocab]"]
        Logits2 --> Argmax2["Argmax"]
        Argmax2 --> Token2["预测 Token: '一种'" ]
    end
```

### 关键特点：
1. **无法并行生成**：生成第 $t$ 个词必须等待第 $t-1$ 个词计算完毕并反馈回输入端，因此底层计算无法在时间维度上开启并行。
2. **离散采样**：从连续的浮点 Logits 转化为离散的整型 Token ID，这一步决定了下一步输入的词嵌入（Embedding Lookup）。

---

## 3. 朴素 Greedy 解码的工程瓶颈与缺点

尽管 Greedy Search 逻辑简单且没有任何随机抖动，但在工业界部署与端侧应用中存在显著缺陷：

### 3.1 局部最优不等于全局最优
Greedy Search 仅保证每一步单词概率最大，但可能导致后续整体概率极低。
* 示例：选择高频词 `the` 可能导致句子陷入死胡同，而选择次高词 `a` 后面可能接极高概率的高质量回答。
* *注：Beam Search 虽然能保留 Top-B 路径以追求全局最优，但其内存消耗是 Greedy Search 的 $B$ 倍（需要保留 $B$ 组 KV Cache），在手机等端侧极度受限的设备上通常代价过于高昂。*

### 3.2 退化与死循环 (Repetition Loop)
由于概率分布分布尖锐且确定，Greedy Search 在生成长文本时极易陷入无限重复循环（如 `"apple is fruit fruit fruit..."`）。
* **工程修补方法**：引入 **重复惩罚 (Repetition Penalty)** 机制，降低已生成 Token 的 Logit 值：
  $$\text{logits}[i] = \begin{cases} \text{logits}[i] / \theta & \text{if } \text{logits}[i] < 0 \\ \text{logits}[i] \cdot (1/\theta) & \text{if } \text{logits}[i] \ge 0 \end{cases} \quad (\theta > 1.0)$$

### 3.3 无缓存时的 $O(N^2)$ 复杂度暴涨
在没有引入 **KV Cache** 的朴素实现中，当生成第 $t$ 个 Token 时，必须重新将前 $t-1$ 个 Token 连同第 $t$ 个 Token 一起送入 Transformer 重新计算一次全量 Attention Map。
* 生成 $N$ 个 Token 的总计算量为 $\sum_{t=1}^N O(t^2) = O(N^3)$，导致生成速度随着长度增加而急速急剧恶化！

---

## 4. 端侧 AI 部署考量

1. **显存/内存极小化**：Greedy Search 不需要维护采样状态（随机数种子）或 Beam 候选树，内存开销最小，适合低功耗 SoC（如 IoT 摄像头、车机 MCU）。
2. **确定性与可测试性**：对于端侧定损 Agent、自动代码生成或结构化 JSON 提取等任务，确定性的输出能够保证规则校验（JSON Schema Validation）的可靠性。
3. **EOS/EOT 早停判定**：在解码循环中，必须每步检测输出 Token 是否为终止符（如 `<|endoftext|>` 或 `<|im_end|>`）。一旦命中 EOS，应立即中断循环释放 CPU/GPU 算力。

---

## 5. 实战演练与代码验证

我们将基于 NumPy 模拟一个自回归解码循环，对比**无 Cache 情况下**逐 Token 生成的耗时增长现象。

```python
import numpy as np
import time

def dummy_transformer_block(input_seq: np.ndarray) -> np.ndarray:
    """
    模拟 Transformer 计算（无 KV Cache 朴素版本）
    input_seq: Shape [SeqLen, HiddenDim]
    returns: Logits [1, VocabSize] (仅取最后一个 Token 的输出概率)
    """
    seq_len, hidden_dim = input_seq.shape
    vocab_size = 1000
    
    # 模拟全量 Attention 乘法 QK^T: [SeqLen, SeqLen]
    attention_map = np.matmul(input_seq, input_seq.T) / np.sqrt(hidden_dim)
    # 模拟矩阵乘法计算量 (增加一些简单循环模拟耗时)
    hidden = np.matmul(attention_map, input_seq)
    
    # 取最后一个位置的向量输出映射到 Vocab
    last_hidden = hidden[-1, :] # Shape: [HiddenDim]
    W_out = np.random.randn(hidden_dim, vocab_size) * 0.01
    logits = np.matmul(last_hidden, W_out) # Shape: [VocabSize]
    return logits

def greedy_decode(prompt_ids: list, max_new_tokens: int = 10):
    """
    朴素 Greedy Search 自回归生成循环
    """
    vocab_size = 1000
    hidden_dim = 64
    # 随机初始化 Embeddings 表 [VocabSize, HiddenDim]
    embedding_table = np.random.randn(vocab_size, hidden_dim)
    
    generated_ids = list(prompt_ids)
    step_times = []
    
    print(f"开始 Greedy 解码，初始 Prompt 长度: {len(prompt_ids)}")
    
    for step in range(max_new_tokens):
        t_start = time.perf_counter()
        
        # 1. 将当前累加的所有 Token IDs 转换为 Embedding 张量
        current_seq_emb = embedding_table[generated_ids] # Shape: [CurrentSeqLen, HiddenDim]
        
        # 2. 前向传播，获取最后一个 Token 的 Logits
        logits = dummy_transformer_block(current_seq_emb)
        
        # 3. Argmax 贪婪选择概率最大的 Token ID
        next_token_id = int(np.argmax(logits))
        
        # 4. 追加到已生成序列
        generated_ids.append(next_token_id)
        
        t_end = time.perf_counter()
        step_time_ms = (t_end - t_start) * 1000
        step_times.append(step_time_ms)
        
        print(f"Step {step+1:02d} | 预测 Token ID: {next_token_id:3d} | 当前序列长度: {len(generated_ids)} | 步耗时: {step_time_ms:.3f} ms")
        
    return generated_ids, step_times

if __name__ == "__main__":
    np.random.seed(42)
    prompt = [10, 25, 42] # 初始 3 个 Token
    output_tokens, times = greedy_decode(prompt, max_new_tokens=8)
    print("\n[实验观察]: 无 Cache 情况下，步耗时随着序列长度增长呈现上升趋势！")
```

---

## 6. 思考与课后练习

### 思考题 1：Repetition Penalty 实现
请在上述代码中增加 `apply_repetition_penalty(logits, generated_ids, penalty=1.2)` 函数。
* **思考**：对于已经在 `generated_ids` 中出现过的 Token，如何根据 Logit 正负区分使用 `/ penalty` 或 `* penalty`？

### 思考题 2：Beam Search 显存推导
假设 Beam Width $B = 4$，序列长度 $S = 2048$，模型层数 $L = 32$，隐藏维度 $D = 4096$。
* 请手算：相较于 Greedy Search，Beam Search 在解码阶段维系 $B$ 个独立候选路径时，KV Cache 显存需要翻几倍？为什么端侧设备极少开大 Beam Search？

---

> [!TIP]
> **本节小结**：
> 自回归解码将“神经网络前向传播”封装成了“按 Token 驱动的串行状态机”。掌握 Greedy Search 的 Argmax 与序列递增过程，是理解后文 KV Cache 优化与 Top-P 采样的起点。
