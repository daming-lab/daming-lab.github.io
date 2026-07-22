# Day 17: KV Cache 理论推演

在 **AI Edge 知识图谱** 的 **感知与表示图式** 中，**KV Cache（键值缓存）** 是理解端侧大模型能够实现实时流式回答的“第一性原理”关键技术。它代表了经典的 **“空间换时间”** 算法思想在深度学习推理中的极致应用。

今天我们将通过数学推导、计算复杂度对比以及显存占用公式，彻底摸透 KV Cache 的底层逻辑。

---

## 1. 为什么自回归生成存在严重“冗余计算”？

在 Day 15 的朴素自回归解码中，我们发现每生成一个新的 Token，耗时都在显著增加。我们来观察第 $t$ 步生成时，Attention 内部发生了什么：

假设当前已有序列输入为 $[x_1, x_2, \dots, x_{t-1}]$，现在要生成第 $t$ 个词：

$$\text{Attention Score}_t = \text{Softmax}\left(\frac{Q_{1:t} K_{1:t}^T}{\sqrt{d_k}}\right) V_{1:t}$$

### 冗余计算痛点：
当生成第 $t$ 个词时：
1. $x_1, x_2, \dots, x_{t-1}$ 的特征向量早已在前 $t-1$ 步计算过。
2. 它们经过权重矩阵 $W_K, W_V$ 投影得到的历史键向量 $K_{1:t-1}$ 和值向量 $V_{1:t-1}$ 是**静态不变的**！
3. 如果每次都把前 $t-1$ 个 Token 重新传入 Transformer，模型将会把 $W_Q, W_K, W_V, W_{\text{MLP}}$ 等所有层的权重对历史 Token 重新乘一遍。

**时间复杂度分析**：
- 无 Cache 情况下，生成长度为 $N$ 的序列，总计算量为：
  $$\sum_{t=1}^{N} O(t) = O(N^2) \quad \text{(仅考虑 Attention 算子)}$$
  如果加上前向传播 GEMM 的重算，整体计算复杂度高达 $O(N^3)$！

---

## 2. 空间换时间的第一性原理与复杂度降维

为了消除 $99\%$ 的重复计算，**KV Cache** 的核心逻辑是：
> **只计算当前新输入 Token $x_t$ 的 $q_t, k_t, v_t$；历史的 $K_{1:t-1}$ 和 $V_{1:t-1}$ 直接从内存/显存 Cache 中读取，并将新的 $k_t, v_t$ 动态追加（Append）到 Cache 中。**

```mermaid
graph TD
    subgraph MemoryCache["KV Cache 存储区 (DRAM / VRAM)"]
        K_Hist["历史 Key 缓存: [K_1, K_2, ..., K_t-1]"]
        V_Hist["历史 Value 缓存: [V_1, V_2, ..., V_t-1]"]
    end

    InputNew["当前单 Token: x_t (S=1)"] --> Projection["投影生成单向量: q_t, k_t, v_t"]
    
    k_t -->|拼接追加| K_Hist
    v_t -->|拼接追加| V_Hist
    
    K_Hist --> CompleteK["完整 Key 向量: K_{1:t}"]
    V_Hist --> CompleteV["完整 Value 向量: V_{1:t}"]
    
    Projection --> q_t["当前 Query 向量: q_t"]
    
    q_t & CompleteK --> DotProduct["点积 q_t · K_{1:t}^T / sqrt(d_k)"]
    DotProduct --> Softmax["Softmax (注意力得分)"]
    Softmax & CompleteV --> WeightedSum["加权求和 · V_{1:t}"]
    WeightedSum --> Output["输出当前 Token 隐藏向量"]
```

### 复杂度对比：
- **引入 KV Cache 后**：
  - 每一步前向 GEMM 计算量由 $O(t \cdot D^2)$ 降低到恒定的 $O(1 \cdot D^2)$！
  - 总体前向传播计算复杂度从 $O(N^3)$ 彻底降为 $O(N^2)$（如果考虑 Attention 内部）/ 线性 $O(N)$（GEMM 部分）。

---

## 3. 显存/内存开销的精确推导公式

天下没有免费的午餐。“空间换时间”意味着我们需要开辟额外的内存空间来存放随着时间持续增长的 Key 和 Value 张量。

在端侧 AI 部署（如 8GB/12GB 内存的手机或树莓派）中，**KV Cache 往往是卡死最大上下文长度（Context Length）的第一元凶**。

### 3.1 显存占用通用推导公式

对于一个基于 Transformer 架构的模型，其 KV Cache 占据的内存字节数为：

$$\text{Memory}_{\text{KVCache}} = 2 \times b \times l \times s \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_elem}$$

其中参数含义：
- $2$: 分别存储 **Key** 和 **Value** 两个张量。
- $b$: Batch Size（批处理大小，端侧通常 $b=1$）。
- $l$: 网络总层数 (Number of Layers, 如 $32$).
- $s$: 序列长度 (Sequence Length, 当前上下文 Token 总数).
- $n_{\text{kv\_heads}}$: KV 注意力头数（MHA 下等于 $n_{\text{heads}}$，GQA/MQA 下小于 $n_{\text{heads}}$）。
- $d_{\text{head}}$: 每个头的维度 ($\text{Head Dim} = d_{\text{model}} / n_{\text{heads}}$).
- $\text{bytes\_per\_elem}$: 元素数据类型精度（FP16/BF16 为 2 Bytes, FP32 为 4 Bytes, INT8 为 1 Byte）。

### 3.2 常见端侧模型 KV Cache 显存开销对照表 (Batch=1, FP16)

| 模型架构 | 层数 ($l$) | 头数 ($n_{\text{heads}}$) | KV头数 ($n_{\text{kv\_heads}}$) | 头维度 ($d_{\text{head}}$) | SeqLen=2048 | SeqLen=4096 | SeqLen=8192 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-2-7B** (MHA) | 32 | 32 | **32** | 128 | **1.00 GB** | **2.00 GB** | **4.00 GB** |
| **Llama-3-8B** (GQA) | 32 | 32 | **8** | 128 | **0.25 GB** | **0.50 GB** | **1.00 GB** |
| **Qwen-2.5-7B** (GQA) | 28 | 28 | **4** | 128 | **0.14 GB** | **0.28 GB** | **0.56 GB** |

> [!TIP]
> **物理观察**：
> 采用了 **GQA (Grouped-Query Attention)** 架构的 Llama-3 与 Qwen-2.5，其 KV Cache 显存占用相比传统 MHA 的 Llama-2 **剧降 75% ~ 87.5%**！这也是为什么现代端侧 LLM 毫无例外全部转向 GQA 架构的物理原因。

---

## 4. 关键疑问与端侧“KV Cache 危机”

### 4.1 为什么只缓存 K 和 V，而不缓存 Q (Query)？
- **Query 的物理意义**是“由当前 Token 发起的查询”。
- 当时间步推进到 $t+1$ 时，计算 Attention 使用的是 $q_{t+1}$，历史的 $q_1, q_2, \dots, q_t$ 已经失去了查询价值，在未来的计算中**永远不会再被用到**。
- 因此，Q 向量随算随用，用完即丢，无需任何缓存。

### 4.2 端侧部署中的三大 Cache 痛点
1. **动态内存碎片化 (Memory Fragmentation)**：使用 `np.concatenate` 或 `torch.cat` 动态扩容张量会导致频繁的内存申请与拷贝，引发内存碎片并降低 TPS。
2. **长文本 OOM 溢出**：随着对话轮次增加，KV Cache 体积线性膨胀，极易触发 Android Low Memory Killer (LMK)。
3. **前沿解决策略**：
   - **PagedAttention (vLLM)**：借鉴操作系统虚拟内存分页思想，将 KV Cache 切碎存放在不连续的物理内存块页（Pages）中。
   - **Sliding Window Attention (SWA / Rolling Cache)**：仅保留最近 $W$ 个 Token 的 KV Cache，淘汰旧 Token。
   - **KV Cache 量化**：将 FP16 的 Cache 实时量化为 INT8 / INT4 存储。

---

## 5. 实战演练：手写 KV Cache 显存计算器

我们编写一个 Python 工具，帮助端侧工程师在部署模型前精确推算其在特定芯片上的 KV Cache 内存开销。

```python
def calculate_kv_cache_memory(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    precision_bytes: float = 2.0  # 2.0 for FP16, 1.0 for INT8
) -> dict:
    """
    精确计算 KV Cache 显存/内存占用
    """
    # 1. 单个 Token 在单层占据的 Bytes: 2 (Key and Value) * num_kv_heads * head_dim * precision
    bytes_per_token_per_layer = 2 * num_kv_heads * head_dim * precision_bytes
    
    # 2. 所有层在当前 seq_len 下的总 Bytes
    total_bytes = batch_size * num_layers * seq_len * bytes_per_token_per_layer
    
    # 转换单位
    total_mb = total_bytes / (1024 ** 2)
    total_gb = total_bytes / (1024 ** 3)
    
    return {
        "total_bytes": total_bytes,
        "total_mb": round(total_mb, 2),
        "total_gb": round(total_gb, 4),
        "per_token_kb": round(bytes_per_token_per_layer * num_layers / 1024, 2)
    }

if __name__ == "__main__":
    print("=== 端侧大模型 KV Cache 内存开销预算分析 ===")
    
    # 场景 1: Llama-2-7B (MHA, 32 KV Heads, FP16)
    llama2_res = calculate_kv_cache_memory(
        num_layers=32, num_kv_heads=32, head_dim=128, seq_len=4096, precision_bytes=2.0
    )
    print(f"\n1. Llama-2-7B (MHA / FP16) @ SeqLen=4096:")
    print(f"   - 单个 Token 增加内存: {llama2_res['per_token_kb']} KB")
    print(f"   - 总 KV Cache 开销: {llama2_res['total_gb']} GB ({llama2_res['total_mb']} MB)")
    
    # 场景 2: Llama-3-8B (GQA, 8 KV Heads, FP16)
    llama3_res = calculate_kv_cache_memory(
        num_layers=32, num_kv_heads=8, head_dim=128, seq_len=4096, precision_bytes=2.0
    )
    print(f"\n2. Llama-3-8B (GQA / FP16) @ SeqLen=4096:")
    print(f"   - 单个 Token 增加内存: {llama3_res['per_token_kb']} KB")
    print(f"   - 总 KV Cache 开销: {llama3_res['total_gb']} GB ({llama3_res['total_mb']} MB)")

    # 场景 3: Llama-3-8B (GQA, 8 KV Heads, INT8 量化)
    llama3_int8_res = calculate_kv_cache_memory(
        num_layers=32, num_kv_heads=8, head_dim=128, seq_len=4096, precision_bytes=1.0
    )
    print(f"\n3. Llama-3-8B (GQA / INT8 量化) @ SeqLen=4096:")
    print(f"   - 单个 Token 增加内存: {llama3_int8_res['per_token_kb']} KB")
    print(f"   - 总 KV Cache 开销: {llama3_int8_res['total_gb']} GB ({llama3_int8_res['total_mb']} MB)")
```

---

## 6. 思考与课后练习

### 思考题 1：StreamingLLM 论文机制
在极长对话中，如果只保留最近 $W$ 个 Token 的 KV Cache（Sliding Window），模型会直接丢掉语法能力变成“瞎子”。但 StreamingLLM 发现：**只要永久保留 Prompt 前 4 个 Token (Attention Sink) + 最近 $W$ 个 Token 的 KV Cache**，模型就能无限生成而不崩塌。
* 结合 Attention Softmax 机制，思考为什么序列开头的第 1~4 个 Token 会凝聚极高比例的 Attention Score？

### 思考题 2：GQA 广播机制 (Broadcast)
在 GQA 架构中，Query 头数为 32，Key/Value 头数为 8（倍率 4）。当读取 KV Cache 计算 $q_t \cdot K_{1:t}^T$ 时：
* 如何通过 `np.repeat` 或维度扩展（Broadcasting），在不物理复制内存的前提下完成点积矩阵运算？

---

> [!IMPORTANT]
> **本节小结**：
> KV Cache 将自回归推理的复杂度从 $O(N^3)$ 压缩至 $O(N^2)$，代价是随着序列增长吞噬显存。掌握 KV Cache 的数学计算公式与 GQA 降本原理，是进行端侧架构设计与内存调优的核心功底。
