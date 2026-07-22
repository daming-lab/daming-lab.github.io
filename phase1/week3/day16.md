# Day 16: Prefill 预填充与 Decode 解码阶段

在 **AI Edge 知识图谱（基于认知图式）** 中，**性能瓶颈判定（Compute-bound vs Memory-bound）** 是决定大模型能否在端侧流畅运行的核心图式。大语言模型的推理过程并非一成不变，而是由两个计算特性截然不同的阶段组成：**Prefill（预填充）阶段** 与 **Decode（解码）阶段**。

理解这两阶段的物理本质与硬件瓶颈差异，是调优首词延迟（TTFT）与吞吐量（TPS）的前提。

---

## 1. 大模型推理生命周期的“两段式”拆解

当用户向端侧大模型发送一句 Prompt（例如：“请用 Python 实现归并排序”），模型的推理解码生命周期划分为以下两个阶段：

```mermaid
graph TD
    subgraph Phase1["1. Prefill 阶段 (Context Phase)"]
        Prompt["输入 Prompt: [Token_1, Token_2, ..., Token_S]<br/>例如 S = 512"] --> GEMM["并行矩阵乘法 GEMM<br/>计算 Q, K, V 张量"]
        GEMM --> Attn1["全量 Attention Map 计算"]
        Attn1 --> FirstToken["输出第一个 Token (TTFT)<br/>并填充初始化 KV Cache"]
    end

    subgraph Phase2["2. Decode 阶段 (Generation Phase)"]
        FirstToken --> Step1["输入单个 Token: [Token_t] (S=1)"]
        Step1 --> GEMV["矩阵-向量乘法 GEMV<br/>读出全部权重 + 读取 KV Cache"]
        GEMV --> Attn2["增量 Attention 计算"]
        Attn2 --> NextToken["输出下一个 Token_t+1"]
        NextToken -.->|循环 N 次| Step1
    end
```

### 1.1 Prefill 阶段 (预填充 / Prompt Phase)
* **任务**：一次性处理用户输入的全部 Prompt 序列（包含 $S$ 个 Token）。
* **并行性**：Prompt 中所有已知 Token 的 Q, K, V 投影和前馈网络计算均可**并行化（Parallelized）**执行。
* **产出**：输出序列的第 $S+1$ 个 Token（即生成回答的第一个词），同时生成 Prompt 中所有 Token 的 Key 和 Value 并写入 **KV Cache**。

### 1.2 Decode 阶段 (解码 / Generation Phase)
* **任务**：逐个生成后续的 Token，直到遇到终止符 EOS 或达到最大长度。
* **串行性**：每次输入的序列长度 $S = 1$（仅包含上一个刚生成的 Token）。
* **产出**：每步只预测并输出 1 个新 Token。

---

## 2. 计算瓶颈分析：Compute-bound vs Memory-bound

这两个阶段虽然运行在同一个 Transformer 网络结构上，但由于**输入 Batch/SeqLen 维度不同**，它们对端侧芯片（CPU / GPU / NPU / Apple ANE）提出了截然不同的硬件诉求：

| 维度 | Prefill 阶段 (预填充) | Decode 阶段 (逐词解码) |
| :--- | :--- | :--- |
| **单次输入序列长度** | $S \gg 1$ (如 $512, 2048, 8192$) | $S = 1$ (仅单 Token) |
| **底层算子主要形态** | **GEMM** (General Matrix-Matrix Multiply) | **GEMV** (General Matrix-Vector Multiply) |
| **算术强度 (Arithmetic Intensity)** | **高** (FLOPs / Byte 极大) | **极低** (FLOPs / Byte 极小) |
| **核心性能瓶颈** | **算力密集型 (Compute-bound)** | **访存密集型 (Memory-bound)** |
| **硬件决定因素** | 芯片算力上限 $P_{\text{max}}$ (TFLOPS) | 内存/显存带宽上限 $B_{\text{max}}$ (GB/s) |
| **关键优化指标** | **TTFT** (Time To First Token) | **TPOT** (Time Per Output Token) / **TPS** |

---

## 3. Roofline 模型与端侧 SoC 物理解析

为什么移动端手机在处理长文本 Prompt 时芯片发热、ALU 满载，而在逐字输出文本时芯片算力利用率只有 5% 以下？我们可以用计算机体系结构中的 **Roofline 模型** 进行原理解释：

### 3.1 算术强度公式 (Arithmetic Intensity)

$$\text{Arithmetic Intensity} = \frac{\text{总计算量 (FLOPs)}}{\text{总内存访存量 (Bytes)}}$$

设模型参数量为 $W$（例如 Llama-3-8B $\approx 8 \times 10^9$ 个参数），在 FP16 精度下模型权重体积为 $2W = 16\text{ GB}$：

1. **Decode 阶段 ($S=1$)**：
   - 每生成 1 个 Token，需要将整个模型的 16 GB 权重从 DRAM 搬运到芯片内部 SRAM/Cache 中。
   - 发生的矩阵向量乘法计算量 $\approx 2W = 16 \times 10^9\text{ FLOPs}$。
   - **算术强度** $= \frac{2W \text{ FLOPs}}{2W \text{ Bytes}} = 1 \text{ FLOP/Byte}$！
   
   > [!WARNING]
   > 算术强度仅为 $1\text{ FLOP/Byte}$！对于算力 $100\text{ TFLOPS}$ 但内存带宽仅 $100\text{ GB/s}$ 的端侧芯片而言，芯片的矩阵乘法单元在 99% 的时间里都在**干等内存数据的传输**。

2. **Prefill 阶段 ($S=512$)**：
   - 一次性处理 512 个 Token，搬运同样的 16 GB 权重。
   - 计算量 $\approx 2W \times 512 = 8.192 \times 10^{12}\text{ FLOPs}$。
   - **算术强度** $= \frac{2W \times 512}{2W} = 512 \text{ FLOPs/Byte}$！
   - 算术强度超越硬件拐点（Roofline 饱和点），芯片的矩阵乘法核心（如 Tensor Core / NPU 向量引擎）被全面激活并达到算力峰值。

```
可达到的性能
(GFLOPS)
  ^
  |                     /------------------------- 硬件算力峰值上限 P_max (Compute-bound 区域)
  |                    /  (Prefill 阶段在此区域)
  |                   /
  |                  /
  |                 /  <-- 瓶颈转换点 (Roofline Knee Point)
  |                /
  |               /
  |              / (Decode 阶段在此区域)
  |             /
  +------------+---------------------------------> 算术强度 (FLOPs/Byte)
            带宽瓶颈区 (Memory-bound)
```

---

## 4. 端侧 AI 部署优化策略分层

针对 Prefill 与 Decode 不同的物理瓶颈，工业界采用了分而治之的优化策略：

### 4.1 针对 Prefill (Compute-bound) 的优化
1. **FlashAttention / FlashDecoding**：利用 GPU SRAM / NPU Local Memory 分块（Tiling）算法，减少 Attention Map 读写全局显存的开销。
2. **算子融合 (Operator Fusion)**：将 QKV 投影矩阵合并为一个大矩阵 GEMM 计算，提升硬件利用率。

### 4.2 针对 Decode (Memory-bound) 的优化
1. **模型量化 (Weight-Only Quantization)**：将 16 GB 权重从 FP16 压到 INT4（仅需 4 GB），使每次生成的访存数据量直接减少到 1/4，**Decode TPS 理论上限提升 4 倍**！
2. **KV Cache 缓存优化**：避免每次重复搬运历史 K, V 向量。
3. **Chunked Prefill / 预填解码混合**：将长 Prefill 切割成 Chunk 插入到 Decode 批处理中，平滑系统延迟。

---

## 5. 实战演练：Prefill 与 Decode 性能模拟测试

我们编写一个 Python 脚本，模拟相同的 Transformer 权重在 Prefill ($S=256$) 与 Decode ($S=1$) 阶段的计算量与带宽要求差异。

```python
import numpy as np
import time

class LLMInferenceSimulator:
    def __init__(self, hidden_dim=4096, num_layers=32, vocab_size=32000):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        
        # 简单估算权重参数量 (仅算线性层)
        # 每层: 4 个 QKV/O 投影 (4 * D^2) + MLP (8 * D^2 for SwiGLU) = 12 * D^2
        self.params_per_layer = 12 * (hidden_dim ** 2)
        self.total_params = self.params_per_layer * num_layers
        # 假定 FP16 精度 (每参数 2 Bytes)
        self.model_size_gb = (self.total_params * 2) / (1024 ** 3)
        
    def simulate_prefill(self, prompt_len=256):
        """ 模拟 Prefill 阶段 (S = prompt_len) """
        # 计算量 FLOPs: 2 * Params * SeqLen
        flops = 2 * self.total_params * prompt_len
        # 访存量 Bytes: 权重体积 + 输入输出
        bytes_transferred = self.total_params * 2 + (prompt_len * self.hidden_dim * 2)
        intensity = flops / bytes_transferred
        
        return flops, bytes_transferred, intensity

    def simulate_decode_step(self):
        """ 模拟 Decode 阶段的 1 步 (S = 1) """
        # 计算量 FLOPs: 2 * Params * 1
        flops = 2 * self.total_params * 1
        # 访存量 Bytes: 权重体积 (每次必须全量搬运)
        bytes_transferred = self.total_params * 2 + (1 * self.hidden_dim * 2)
        intensity = flops / bytes_transferred
        
        return flops, bytes_transferred, intensity

if __name__ == "__main__":
    # 建立一个近似 7B 模型的模拟器
    sim = LLMInferenceSimulator(hidden_dim=4096, num_layers=32)
    print(f"=== 模拟模型参数量: {sim.total_params / 1e9:.2f} B | FP16 模型体积: {sim.model_size_gb:.2f} GB ===")
    
    prefill_flops, prefill_bytes, prefill_intensity = sim.simulate_prefill(prompt_len=256)
    decode_flops, decode_bytes, decode_intensity = sim.simulate_decode_step()
    
    print("\n[Prefill 阶段 (Prompt=256)]:")
    print(f"  - 总计算量: {prefill_flops / 1e12:.3f} TFLOPs")
    print(f"  - 访存需求: {prefill_bytes / 1e9:.3f} GB")
    print(f"  - 算术强度: {prefill_intensity:.1f} FLOPs/Byte (Compute-bound 算力密集型)")
    
    print("\n[Decode 阶段 (单步 S=1)]:")
    print(f"  - 总计算量: {decode_flops / 1e9:.3f} GFLOPs")
    print(f"  - 访存需求: {decode_bytes / 1e9:.3f} GB")
    print(f"  - 算术强度: {decode_intensity:.1f} FLOPs/Byte (Memory-bound 访存密集型)")
    
    print("\n[物理直觉总结]: 生成 1 个词需要的访存量与处理 256 个词的 Prompt 几乎完全相同！")
```

---

## 6. 思考与课后练习

### 思考题 1：端侧带宽上限计算
假设某款智能手机芯片（如 LPDDR5 内存）实测有效带宽为 $64\text{ GB/s}$。
* 若运行一个未量化的 $7\text{B}$ FP16 模型（体积 $14\text{ GB}$），在没有其他系统开销的前提下，该手机解码阶段的 **TPS 物理理论极限**是多少？
* 若将其量化为 INT4（体积 $3.5\text{ GB}$），理论 TPS 变为多少？

### 思考题 2：Prefill 与 Decode 的并发冲突
在端侧多任务或多线程场景下，如果同时启动一个长 Prompt 的 Prefill 和一个正在逐字输出的 Decode 任务，为什么系统的响应延迟（TPOT）会出现剧烈卡顿（Jitter）？端侧引擎通常采用什么调度策略解耦？

---

> [!IMPORTANT]
> **本节小结**：
> 牢记 **Prefill 拼算力（TFLOPS），Decode 拼带宽（GB/s）**。端侧优化大模型的本质，就是在 Prefill 阶段榨干 NPU/GPU 核心算力，在 Decode 阶段通过量化与 Cache 极力压缩每次搬运的内存体积。
