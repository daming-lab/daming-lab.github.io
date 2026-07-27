# 端侧 AI 与大模型术语词典 (Glossary)

本文档用于记录 AI 边缘计算、Transformer 架构与大模型（LLM）开发中常见的名词缩写、英文全称、中文释义以及端侧工程视角下的简要解释。

---

## 快速检索表 (Quick Lookup)

| 缩写 / 术语 | 英文全称 | 中文名称 | 一句话核心功能 |
| :--- | :--- | :--- | :--- |
| **MLP** | Multi-Layer Perceptron | 多层感知机 | 由全连接层和非线性激活函数交替叠加构成的特征提取单元。 |
| **FFN** | Feed-Forward Network | 前馈神经网络 | 特指 Transformer 中跟随在 MHA 后的位置无关（Position-wise）升降维与激活层。 |
| **MHA** | Multi-Head Attention | 多头注意力机制 | 允许模型在不同子空间并行捕捉 Token 序列之间（时间轴）的横向关联。 |
| **Token** | Token | 词元 / 符号 | 大模型处理文本/数据的最小离散语义单元（如单词、子词或字符）。 |
| **$d_{model}$ / $C$** | Input Feature Dimension / Hidden Size | 输入特征维度 / 隐藏层维度 | 表示单个样本或 Token 内部包含的隐层向量长度（通道数）。 |
| **Transformer Block** | Transformer Block | Transformer 模块/层 | 大模型的基本重复构建单元，包含 MHA、FFN、RMSNorm 及残差连接。 |
| **Cover's Theorem** | Cover's Theorem | Cover 定理 | 模式识别定理：非线性映射至高维空间后，复杂特征更易线性可分。 |
| **Superposition** | Superposition & Entanglement | 特征叠加态与特征纠缠 | 低维空间容纳过量语义特征时的非正交混杂现象，引发 Cross-talk 干扰。 |

---

## 术语详细解析

### 1. MLP (Multi-Layer Perceptron)
* **中文名称**：多层感知机
* **英文全称**：Multi-Layer Perceptron
* **基本概念**：深度学习中最经典的前馈神经网络形式，通常由输入层、一个或多个隐藏层（包含非线性激活函数）和输出层组成。层与层之间采用全连接（Fully Connected）方式。
* **端侧/工程视角**：
  * 计算公式：$\mathbf{y} = \text{Act}(\mathbf{X} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2$。
  * 必须使用非线性激活函数（如 GELU, SwiGLU, ReLU），否则多层线性变换会退化为单层矩阵乘法。
  * 在端侧硬件上，MLP 属于标准的 **Memory-Bound（内存带宽受限）** 算子，通常占用模型绝大部分参数量（~67%）。

---

### 2. FFN (Feed-Forward Network)
* **中文名称**：前馈神经网络
* **英文全称**：Feed-Forward Network
* **基本概念**：数据单向流动（不构成循环回路）的网络结构总称。在 Transformer 规范中，**FFN 与 MLP 经常混用**，特指位于 Attention 层之后的位置无关（Position-wise）神经网络块。
* **端侧/工程视角**：
  * **维度变换路径**：通常将输入向量从 $d_{model}$ 升维至 $d_{ff}$（如 $4 \times d_{model}$ 或 $\frac{8}{3} d_{model}$），施加激活函数后再降维回 $d_{model}$。
  * 现代大模型（如 Llama 3, Qwen 2.5）普遍采用基于门控单元的 **SwiGLU** 替代传统 FFN。
  * 在端侧部署时，FFN 是算子融合（Operator Fusion，如 `Linear + Activation + Linear` 融合）与权重量化（INT4/INT8）的主要优化目标。

---

### 3. MHA (Multi-Head Attention)
* **中文名称**：多头注意力机制
* **英文全称**：Multi-Head Attention
* **基本概念**：Transformer 架构的关键创新。将 Query ($Q$)、Key ($K$)、Value ($V$) 维度切分为 $h$ 个独立的“头”（Heads），在多个投影子空间中并行计算 Softmax 注意力图，最后将各头的输出拼接（Concat）并投影回原维度。
* **端侧/工程视角**：
  * 计算公式：$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$。
  * 负责让序列中不同的 **Token 之间进行信息交互（时间轴上的横向关联）**。
  * 端侧部署挑战：长文本下的 $Q K^T$ 矩阵二次方空间复杂度（$O(T^2)$），衍生出 FlashAttention、Grouped-Query Attention (GQA) 与 KV-Cache 内存池优化技术。

---

### 4. Token
* **中文名称**：词元 / 符号
* **英文全称**：Token (非缩写)
* **基本概念**：自然语言处理与大模型中文本切分后的基本处理单位。一个 Token 可以是一个单词、一个子词（Subword，如利用 BPE 算法切分的词根）或单个字符。文本经过 Tokenizer（分词器）处理后会转换为离散的数字 ID 序列。
* **端侧/工程视角**：
  * **嵌入层映射 (Embedding)**：输入的每一个 Token ID 通过查找 Lookup Table 映射为一个 $d_{model}$ 维度的连续浮点数向量（Embedding Vector）。
  * **生成指标 (Throughput)**：端侧 LLM 性能评估的核心指标为 **Tokens Per Second (t/s)**（每秒生成的 Token 数）以及 **Time To First Token (TTFT)**（首 Token 延迟）。
  * **吞吐与缓存**：在自回归推理（Decode 阶段）中，模型每次仅处理并生成 1 个 Token，对应的 KV-Cache 增量更新与内存访问效率直接决定了端侧交互的流畅度。

---

### 5. 输入特征维度 ($d_{model}$ / Hidden Size / $C$)
* **中文名称**：输入特征维度 / 隐藏层维度 / 通道数
* **英文全称**：Input Feature Dimension / Hidden Dimension
* **基本概念**：指单个数据样本（如一个 Token 映射后的向量、或特征图上的一个点）在隐藏层中所包含的连续浮点数特征长度。例如在 LLM 中，Qwen2.5-0.5B 的 $d_{model} = 896$，Llama3-8B 的 $d_{model} = 4096$。
* **端侧/工程视角**：
  * **内存布局**：直接决定矩阵乘法算子（GEMM）的内积维度（$K$ 或 $N$），以及张量在内存中的物理字节步长（Strides）。
  * **对齐与 SIMD**：在 ARM NEON 或 Apple AMX 汇编优化中，输入特征维度通常需要按 64-Byte（16 个 float32 或 32 个 fp16）做 Cache Line 对齐以防止跨边界访存瓶颈。

---

### 6. Transformer Block
* **中文名称**：Transformer 模块 / Transformer 层
* **英文全称**：Transformer Block (非缩写)
* **基本概念**：现代大语言模型（LLM）与视觉 Transformer（ViT）的基本重复单元。一个大模型由数个至数十个结构相同的 Transformer Block 垂直串联堆叠而成。每个 Block 内部包含两个核心子层（MHA 负责 Token 间序列交互；FFN 负责 Token 内通道特征提取），并由归一化（LayerNorm/RMSNorm）和残差连接（Residual Connection）支撑。
* **端侧/工程视角**：
  * **等形变换（Shape 守恒）**：输入输出张量形状严格保持为 $[B, T, d_{model}]$，保证深层网络自由堆叠。
  * **正交分工**：MHA 处理时间轴（$1/3$ 参数），FFN/MLP 处理通道轴（$2/3$ 参数，通过 $4\times$ 升维实现高维解耦，详见 [Cover 定理与高维特征解耦](./theory/cover_theorem.md)）。
  * **内存开销**：端侧自回归 Decode 推理时，每个生成的 Token 都需要遍历一遍所有 Block 的权重，是显存占用与内存带宽（Memory Bandwidth）瓶颈的核心驱动单元。

---

### 7. Cover 定理 (Cover's Theorem)
* **中文名称**：Cover 定理 / 高维线性可分定理
* **英文全称**：Cover's Theorem (Thomas M. Cover, 1965)
* **基本概念**：模式识别中的几何定理。指出将低维空间中复杂的非线性模式通过非线性变换映射到高维空间后，样本在更高维度的空间中更容易实现线性可分。
* **端侧/工程视角**：
  * **MLP 升维原理**：Transformer FFN 第一层将维度放大 4 倍（$d_{model} \to 4 d_{model}$），正是在利用 Cover 定理提高高维空间中的线性可分概率（$P \to 100\%$），从而使简单线性变换 $W_2$ 能轻松提炼语义。
  * 详见专题推导与证明：[Cover 定理与高维特征解耦](./theory/cover_theorem.md)。

---

### 8. 特征叠加态与纠缠 (Superposition & Feature Entanglement)
* **中文名称**：特征叠加态与语义特征纠缠
* **英文全称**：Superposition & Feature Entanglement
* **基本概念**：当多维语义特征数远大于独立正交基上限 $d_{model}$ 时，神经网络在低维欧氏空间中以非正交（Nearly Orthogonal）方式混杂存储多种语义的现象。在 MHA 加权混合后，低维向量会产生交叉干扰噪声 (Cross-talk Noise)。
* **端侧/工程视角**：
  * **高维解耦瓶颈**：同维线性变换 $W x$ 无法消除非正交向量的内积干扰，因此必须依靠 FFN 升维（如 $4\times d_{model}$）结合 GELU/Swish 非线性门控进行提纯过滤。
  * 详见专题推导与对比实验：[MHA 语义特征纠缠与高维解耦机制](./theory/mha_feature_entanglement.md)。

---

> [!NOTE]
> 本词典文件将随着技术学习路线持续维护与扩充。


