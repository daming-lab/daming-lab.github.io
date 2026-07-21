# Day 14: 纸面复盘：大模型参数量与显存估算

作为端侧 AI 工程师，在接手一个模型部署任务时，第一件事不是写代码，而是进行**纸面资源核算**。你需要精确口算出模型的参数量、静态权重显存、运行时 KV Cache 内存，并以此评估目标端侧设备（如 8G 内存手机、车机芯片）的带宽与内存缺口。今天，我们将完成本周的复盘，推导核心资源估算公式。

---

## 1. 大模型参数量估算公式推导

假设我们有一个基于 Transformer Decoder-Only 架构的大语言模型，其核心超参数定义如下：
- $h$：隐藏层维度（`hidden_size`，即 $d_{model}$）
- $L$：Transformer Block 的堆叠层数（`num_layers`）
- $V$：词表大小（`vocab_size`）
- $d_{ff}$：前馈网络（MLP）的隐藏维度（在经典结构中通常为 $4h$，在 SwiGLU 中通常为 $\frac{8}{3}h$）

### 1.1 单层 Block 的权重拆解

我们以单层 Block 为单位，累加其中所有线性层的权重矩阵大小（忽略偏置项）：

#### 1. 自动注意力层 (MHA)
- **$Q, K, V$ 投影矩阵**：三个矩阵的维度均为 $[h, h]$，参数量为 $3h^2$。
- **输出投影矩阵 $O$**：将注意力输出合并回隐藏空间，维度为 $[h, h]$，参数量为 $h^2$.
- **MHA 小计**：$3h^2 + h^2 = 4h^2$。

#### 2. 前馈网络层 (MLP)
- **经典两层 MLP**：
  - 第一层升维：维度 $[h, 4h]$，参数量为 $4h^2$。
  - 第二层降维：维度 $[4h, h]$，参数量为 $4h^2$。
  - **经典 MLP 小计**：$4h^2 + 4h^2 = 8h^2$。
- **SwiGLU 变体**（Llama, Qwen 标配，隐藏维度为 $\frac{8}{3}h$）：
  - 门控投影 $W_{\text{gate}}$：维度 $[h, \frac{8}{3}h]$。
  - 升维投影 $W_{\text{up}}$：维度 $[h, \frac{8}{3}h]$。
  - 降维投影 $W_{\text{down}}$：维度 $[\frac{8}{3}h, h]$。
  - **SwiGLU 小计**：$h \times \frac{8}{3}h \times 3 = 8h^2$。

#### 3. 层归一化与其他 (LayerNorm / RMSNorm)
- 每层有 2 个归一化层，参数为可学习的 $\gamma$ 与 $\beta$（维度为 $h$），参数量级为 $O(h)$。相比于 $h^2$ 级别可以忽略不计。

#### 单层 Block 估算小结：
$$\text{Params}_{\text{Block}} \approx \text{Params}_{\text{MHA}} + \text{Params}_{\text{MLP}} \approx 4h^2 + 8h^2 = 12h^2$$

### 1.2 整体模型估算公式
加上输入端的 Embedding 层以及输出端的预测分类头（Vocab Projection）：
- **Embedding 矩阵**：大小为 $V \times h$。
- **LM Head 矩阵**：大小为 $V \times h$（通常与 Embedding 共享权重，若不共享则为 $2 V h$）。

不考虑权重共享的通用总参数量估算公式为：
$$\text{Params}_{\text{Total}} \approx 12h^2 \times L + 2Vh$$

---

## 2. 静态显存与动态显存（KV Cache）估算

模型的实际内存占用分为两大部分：**静态显存（存储模型权重）** 与 **动态显存（推理时缓存与中间激活）**。

### 2.1 静态权重显存（以 7B 模型为例）
静态显存大小完全由模型参数量和参数的**量化精度**决定。

$$\text{Weight Memory (GB)} = \text{Params} \times \text{Bytes per Parameter}$$

| 精度格式 | 每参数占用字节 (Bytes) | 7B 模型静态占用 (GB) | 端侧可承受度 |
| :--- | :---: | :---: | :---: |
| **FP32** | 4 | 28.0 GB | ❌ 移动端/边缘端无法直接加载 |
| **FP16 / BF16** | 2 | 14.0 GB | ⚠️ 仅限 16G 以上高端物理设备 |
| **INT8 量化** | 1 | 7.0 GB | ⚠️ 边缘端可勉强运行，速度偏慢 |
| **INT4 量化** | 0.5 | **3.5 GB** | ✅ 端侧主流部署格式（流畅运行） |

### 2.2 动态显存核心：KV Cache 占用
在自回归（生成式）推理中，每生成一个新词，模型都需要回看历史所有 Token 的 $K$ 和 $V$ 向量。为了避免重复计算，我们将历史的 Key 和 Value 缓存在显存中，这部分显存即为 **KV Cache**。

#### KV Cache 内存计算公式（以 FP16 精度为例）：

$$\text{KV Cache Size (Bytes)} = 4 \times B \times S \times L \times N_{\text{kv}} \times d_{\text{head}}$$

- **$4$**：代表 $K$ 和 $V$ 两个张量（系数为 2），且 FP16 每个元素占 2 字节（$2 \times 2 = 4$）。
- **$B$**：Batch Size（端侧单人单机对话时通常为 $1$）。
- **$S$**：当前上下文的序列总长度（包括 Prompt 与已生成 Token）。
- **$L$**：模型总层数。
- **$N_{\text{kv}}$**：每层中 Key/Value 的头数（在 MHA 中等于 $N_{\text{head}}$，在 GQA 中等于分组头数，如 Llama 3 中 $N_{\text{kv}} = 8$）。
- **$d_{\text{head}}$**：每个头的维度（一般为 128）。

#### 案例算账：Llama 3-8B (GQA 变体)
- 参数：$L = 32$, $N_{\text{kv}} = 8$, $d_{\text{head}} = 128$。
- 在 $B = 1$，上下文长度达 $S = 8192$（8K 窗口）时，动态 KV Cache 占用：
$$\text{Memory} = 4 \times 1 \times 8192 \times 32 \times 8 \times 128 \text{ Bytes} \approx 1,073,741,824 \text{ Bytes} \approx \mathbf{1.0\text{ GB}}$$
即便模型权重做到了 INT4 压缩（3.5GB），8K 上下文下的 KV Cache 也要额外吃掉 1.0GB 的高精度（通常为 FP16）显存！

---

## 3. 端侧部署的死穴：内存带宽瓶颈

很多开发者误以为端侧推理速度慢是因为 CPU/GPU/NPU 的算力（TFLOPS）不够。实际上，自回归生成阶段（Token Generation）是一个典型的 **访存带宽受限 (Memory-Bound)** 任务，而非计算受限。

### 3.1 为什么是内存带宽受限？
在生成每一个 Token 的过程中，模型只处理 $1$ 个 Token 输入。
这意味着硬件必须将**全部 7B 参数权重**从手机物理内存（DRAM）中读取一遍到芯片的 SRAM 中，与这单个向量做乘加计算。
因此，每生成一个字，模型就要“完整搬运一次模型”。

### 3.2 速度上限计算模型
设手机的内存最大物理带宽为 $W$ (GB/s)，量化后的模型大小为 $M$ (GB)：

$$\text{Max Generating Speed (Tokens/s)} \le \frac{W}{M}$$

- **案例 A**：使用一部普通智能手机，内存带宽 $W = 50\text{ GB/s}$。若直接加载 FP16 精度的 7B 模型（$M = 14\text{ GB}$）：
  $$\text{Max Speed} = 50 / 14 \approx \mathbf{3.57\text{ Tokens/s}}$$
  速度极慢，用户体验极差。
- **案例 B**：采用 INT4 量化后，模型大小压缩到 $M = 3.5\text{ GB}$。在相同的内存带宽下：
  $$\text{Max Speed} = 50 / 3.5 \approx \mathbf{14.28\text{ Tokens/s}}$$
  速度直接翻了 4 倍，达到了流畅交互的基准阈值。

这就是**为什么端侧大模型必须进行低比特量化（如 INT4/INT3）**的底层工程逻辑——不是为了存得下，而是为了“搬得快”。

---

## 4. 课后实战复盘

### 4.1 核心组件整合练习
请将本周在各天实现的算子整合到一个规范的文件 `transformer_ops.py` 中，定义如下基础类或函数：
- `softmax_stable(x)`
- `layer_norm(x, gamma, beta)`
- `multi_head_attention(q, k, v)`
- `gelu_approx(x)`
- `TransformerBlock`

### 4.2 口算核算挑战
假设有一款面向端侧优化的轻量级大模型 **Qwen-2.5-0.5B**，其超参数如下：
- $L = 24$, $h = 896$, $V = 151936$。
- 使用 GQA 机制，其中 $N_{\text{head}} = 14$, $N_{\text{kv}} = 2$。
- 请动纸笔口算：
  1. 该模型的近似总参数量是多少？（核对是否在 5 亿参数左右）。
  2. 若该模型采用 INT8 量化，在单机 $B=1$、长度 $S=2048$ 时，其所需的**最小静态权重内存**与**动态 KV Cache 显存**分别是多少？

---

> [!IMPORTANT]
> 纸面估算能力是端侧优化工程师的“门面”。在项目开项和技术面试中，给出硬件参数就能立刻给出带宽和内存天花板，能够极大地展现你的专业深度。
