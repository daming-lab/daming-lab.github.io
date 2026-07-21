# Day 9: 多头注意力 (MHA) 数学实现

多头注意力机制（Multi-Head Attention, MHA）是 Transformer 架构中能够捕捉远距离上下文、进行序列并行计算的核心。在端侧部署时，Attention 往往是**内存瓶颈与计算瓶颈**所在。今天我们将手写 Attention 公式，理解张量维度置换，并探讨端侧优化的关键设计。

---

## 1. 核心数学公式拆解

MHA 的核心是缩放点积注意力（Scaled Dot-Product Attention）：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中各符号代表的维度和物理意义如下：

* **$Q \in \mathbb{R}^{S \times d_k}$ (Query / 查询向量)**：代表“查询意图”，即当前位置的 Token 想要在上下文中寻找什么信息。
* **$K \in \mathbb{R}^{S \times d_k}$ (Key / 键向量)**：代表“被查询键”，即当前位置的 Token 拥有的属性特征，用来与其他 Token 的 Query 进行相似度匹配。
* **$V \in \mathbb{R}^{S \times d_v}$ (Value / 值向量)**：代表“包含的真实特征信息”，即当前位置的 Token 所承载的具体语义内容。
* **$S$ (Sequence Length / 序列长度)**：代表当前输入的文本包含的单词（Token）总数。
* **$d_k$ (Head Dim)**：是每个注意力头的隐藏维度。

---

### 💡 零基础直觉理解：什么是 Q、K、V、S？

如果你是第一次接触 Transformer，可以通过一个**“图书馆检索（搜索引擎）”**的类比来建立直觉：

* **$S$ (Sequence Length / 序列长度)**：
  * **直觉**：文本序列中包含的单词（Token）数量。
  * **类比**：书架上有几本书，或者一段话里有几个词。例如，在句子 `"我想吃水果，最好是苹果"` 中，共有 7 个词/符号，因此 $S = 7$。
* **$Q$ (Query / 查询向量)**：
  * **直觉**：代表**“我想寻找什么信息”**。每个 Token 都会在自己的位置发出一个查询。
  * **类比**：你在搜索引擎里输入的**检索词**。例如，Token `"吃"` 发出的 Query 代表“寻找与‘食物’相关的信息”。
* **$K$ (Key / 键向量)**：
  * **直觉**：代表**“我是什么，我具有哪些特征”**。
  * **类比**：图书馆中每本书的**标签、书名或关键字索引**。例如，Token `"苹果"` 具有的 Key 是“食物”、“水果”。
  * **相似度匹配 ($QK^T$)**：我们将 $Q$ 与所有 $K$ 作点积（计算相关度）。如 `"吃"` 的 Query 与 `"苹果"` 的 Key 高度契合，计算出的相关度得分（Attention Score）就很大；而与标点符号 `“，”` 的 Key 契合度就很低。
* **$V$ (Value / 值向量)**：
  * **直觉**：代表**“我具体的内容是什么”**。
  * **类比**：图书中**具体的内容与知识**。一旦我们计算出“吃”与“苹果”高度相关，我们就会把“苹果”对应的 $Value$ 向量按高权重提取出来，并融合到当前词的最终表达中。

#### 整个 Attention 机制的计算流程如下：
1. **生成向量**：输入数据 $X \in \mathbb{R}^{S \times d_{model}}$ 通过乘上权重矩阵 $W_Q, W_K, W_V$，投影生成三个对应的矩阵 $Q, K, V$。
2. **相关度矩阵计算**：计算 $QK^T \in \mathbb{R}^{S \times S}$，表示每两个 Token 之间两两配对的相关度分数。
3. **缩放与 Softmax**：除以 $\sqrt{d_k}$ 避免梯度消失（详细见下文），然后通过 Softmax 将分数映射为概率分布（即注意力权重矩阵，每行之和为 1）。
4. **加权信息整合**：将注意力权重矩阵乘上值向量 $V$，从而把上下文中所有相关的信息进行加权融合，输出最终的隐藏表示。

### 为什么必须除以缩放因子 $\sqrt{d_k}$？

假设 $Q$ 和 $K$ 中的每个分量都是均值为 0、方差为 1 且彼此独立的随机变量。
则它们的点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的统计特性为：
- 均值 $\mathbb{E}[q \cdot k] = 0$
- 方差 $\text{Var}[q \cdot k] = d_k$

这意味着随着维度 $d_k$ 的增大，点积结果的取值范围（波动范围）会迅速扩大。若直接送入 Softmax 函数：
- 极大的数值会导致 Softmax 输出概率极度集中在最大值上（接近 1），其他值接近 0。
- 此时，Softmax 的导数极小。这会导致**梯度消失（Gradient Vanishing）**，网络停止学习。

**解决方法**：将点积结果除以 $\sqrt{d_k}$，重新将方差归一化到 $1$，保证 Softmax 处于平缓、导数显著的区间。

---

## 2. 多头 (Multi-Head) 机制的维度变换

单头注意力只能关注单一维度下的关联度。多头机制通过将隐藏特征切分为 $N$ 个头（Heads），允许模型同时在不同子空间中提取多角度特征。

### 张量维度置换（Transpose & Reshape）的逻辑：

从输入到输出的张量变换过程（以单 Batch 为例）：

```mermaid
graph TD
    X["输入 X: [SeqLen, d_model]"] --> Project["线性投影 W_Q, W_K, W_V"]
    Project --> QKV["Q, K, V: [SeqLen, d_model]"]
    QKV --> Split["重塑切头 (Reshape): [SeqLen, NumHeads, HeadDim]"]
    Split --> Permute["维度置换 (Transpose): [NumHeads, SeqLen, HeadDim]"]
    Permute --> Matmul["计算 QK^T: [NumHeads, SeqLen, SeqLen]"]
    Matmul --> Softmax["Softmax & Scaled"]
    Softmax --> WeightedV["乘 V: [NumHeads, SeqLen, HeadDim]"]
    WeightedV --> Merge["置换并合并头: [SeqLen, d_model]"]
```

#### 关键步骤：为什么必须置换维度？
对于 $Q$ 和 $K$，重塑后的 Shape 为 `[Batch, SeqLen, NumHeads, HeadDim]`。
如果我们直接进行矩阵乘法，我们要计算的是**每个头内部，不同 Token 之间的相关性**。所以我们需要对齐的是 `SeqLen` 和 `HeadDim`。
因此，必须通过 `transpose` 将其置换为：`[Batch, NumHeads, SeqLen, HeadDim]`。
此时，对齐后两维做矩阵乘法：
$$\text{Attention Map} = \text{MatMul}(Q, K^T) \implies [\text{Batch}, \text{NumHeads}, \text{SeqLen}, \text{SeqLen}]$$
这样就完成了各个头独立的注意力分数计算。

---

## 3. 端侧 AI 部署特殊考量：内存带宽与变体

在端侧大模型（Local LLM）部署中，MHA 经常会拖慢首字输出速度（TTFT）并消耗大量显存，因为有 $O(S^2)$ 级别的 Attention Map 写入内存。

### 3.1 MQA (Multi-Query Attention) 与 GQA (Grouped-Query Attention)

为了加速推理时的 KV Cache 读取，现代模型很少使用原生的 MHA：

* **MHA (多头注意力)**：每个 Query 头都有独立对应的 Key 头和 Value 头。
* **MQA (多查询注意力)**：所有的 Query 头**共享**同一组 Key 和 Value 头。显存占用极小，但容量有损。
* **GQA (分组查询注意力)**：将 Query 头分组，每一组共享一组 Key 和 Value 头（如 Llama 3 采用 8 组）。在速度与效果间取得平衡。

| 机制 | Query 头数 | Key/Value 头数 | 显存 KV Cache 占用 | 适用场景 |
| :--- | :---: | :---: | :---: | :---: |
| **MHA** | 32 | 32 | 100% (基准) | 传统 Transformer / 离线任务 |
| **MQA** | 32 | 1 | $\approx 3\%$ | 极度受限的端侧生成 |
| **GQA** | 32 | 8 | $\approx 25\%$ | 现代端侧 LLM 标准配置 (如 Llama 3) |

### 3.2 FlashAttention 极简原理
在手写 NumPy 代码中，我们需要先计算并存储 `[SeqLen, SeqLen]` 大小的 Attention Map。
但在 GPU/NPU C++ 实现中，`[SeqLen, SeqLen]` 矩阵往往大到无法放入高速 SRAM 缓存，频繁的读写全局显存（DRAM）会导致严重的带宽受限。
**FlashAttention** 利用**分块（Tiling）**和**在线 Softmax（Online Softmax）**技术，使得不需要在内存中保存整个 `[SeqLen, SeqLen]` 矩阵即可算完 Attention，极大节省了访存带宽。

---

## 4. 实战练习：语义注意力分析

本练习模拟分析一句话的语义相关性：“我想吃水果，最好是苹果”。

### 4.1 模拟 Embedding 参考表
我们使用一个 3 维特征空间（分别代表：[食物, 动作, 偏好] 的关联度）来模拟词嵌入：

| Token | 向量 [食物, 动作, 偏好] | 说明 |
| :--- | :--- | :--- |
| 我 | `[0.0, 0.1, 0.1]` | 普通主语 |
| 想 | `[0.1, 0.8, 0.5]` | 意图与动作强关联 |
| 吃 | `[0.6, 1.0, 0.1]` | 核心动词，与食物中度关联 |
| 水果 | `[1.0, 0.0, 0.0]` | 纯食物语义 |
| ， | `[0.0, 0.0, 0.0]` | 无语义符号 |
| 最好是 | `[0.0, 0.2, 1.0]` | 纯偏好说明 |
| 苹果 | `[0.9, 0.1, 0.3]` | 强食物语义，带微弱偏好 |

### 4.2 编写 NumPy 仿真测试

创建并运行包含如下逻辑的 Python 代码：

```python
import numpy as np

# 1. 构建输入张量 X (Shape: [7, 3])
X = np.array([
    [0.0, 0.1, 0.1],  # 我
    [0.1, 0.8, 0.5],  # 想
    [0.6, 1.0, 0.1],  # 吃
    [1.0, 0.0, 0.0],  # 水果
    [0.0, 0.0, 0.0],  # ，
    [0.0, 0.2, 1.0],  # 最好是
    [0.9, 0.1, 0.3],  # 苹果
])

# 2. 定义投影矩阵 (此处设为单位矩阵，以便直接分析词之间的相似度)
W_Q = np.eye(3)
W_K = np.eye(3)
W_V = np.eye(3)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

# 3. 手写 Scaled Dot-Product Attention 函数
def scaled_dot_product_attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    # 点积与缩放
    scores = np.matmul(q, k.T) / np.sqrt(d_k)
    
    # 若有 Mask (屏蔽无效字符)，将对应位置设为极负数
    if mask is not None:
        scores = scores + (mask * -1e9)
        
    # 数值稳定的 Softmax (每一行减去最大值)
    max_scores = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    output = np.matmul(attention_weights, v)
    return output, attention_weights

# 4. 执行计算并观察注意力矩阵
output, attn_weights = scaled_dot_product_attention(Q, K, V)
tokens = ["我", "想", "吃", "水果", "，", "最好是", "苹果"]

print("注意力权重矩阵 (Attention Map):")
for i, token in enumerate(tokens):
    print(f"[{token}] 关注 -> " + " ".join([f"{tokens[j]}:{attn_weights[i, j]:.2f}" for j in range(len(tokens))]))
```

---

## 5. 思考与课后练习

### 思考题 1：Causal Mask（因果屏蔽）在自回归生成中的实现
在 GPT 等 Decoder-Only 模型中，生成第 $t$ 个词时，不能看到第 $t+1$ 个及以后的词（因为尚未生成）。
* **任务**：实现一个下三角 Causal Mask 矩阵。
* **做法**：对于输入大小 $S \times S$ 的注意力得分矩阵，设计一个矩阵使得上三角部分的元素在 Softmax 前被加上 $-10^9$（或者被设为负无穷），从而使其 Softmax 输出概率为 0。

### 思考题 2：GQA 维度重塑挑战
在 GQA 算子实现中，Query 头数一般是 Key/Value 头数的若干倍（如 32 个 Q 头，8 个 KV 头，倍率为 4）。
* 当计算 $Q K^T$ 时，它们的头数不匹配。在硬件实现中，如何高效率地对 KV 进行“广播（Broadcast）”或“复制（Repeat）”以与 Q 进行点积？

---

> [!IMPORTANT]
> 理解多头注意力的张量切分与重塑置换，是编写 CUDA 或汇编加速算子（如实现端侧推理引擎算子）的基本前提。务必亲自动手画一下维度的流转。
