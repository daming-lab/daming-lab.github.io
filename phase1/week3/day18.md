# Day 18: 实战：手动实现 KV Cache (Proto)

经过 Day 17 的理论推演，我们知道了 KV Cache 是提升解码速度、降低计算复杂度的核心关键。今天我们将动手写代码，在 Week 2 组装的 Transformer 模块基础之上，实现一个真正的 **`KVCacheStorage` 缓存管理类**，并改造 `Attention` 接口以支持增量解码 (Incremental Decoding)。

通过前后性能对比测试，你将亲自验证 KV Cache 如何让逐词生成时间从“暴涨”变为“平稳”。

---

## 1. Attention 接口的增量推理改造

在没有 Cache 时，`Attention` 层每次都接收全量序列。加入 Cache 后，接口需要同时兼容 **Prefill** 与 **Decode** 两种阶段：

### 维度流转对比表 (以 Batch=1, NumHeads=4, HeadDim=16 为例)：

| 阶段 | 输入 `x` Shape | `past_key` 输入 Shape | 计算出的当前 `k_new` Shape | 拼接后参与 Attention 的 `K` Shape |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill 阶段** | `[1, PromptLen, D]` | `None` | `[1, 4, PromptLen, 16]` | `[1, 4, PromptLen, 16]` (初始化 Cache) |
| **Decode 步 1** | `[1, 1, D]` | `[1, 4, PromptLen, 16]` | `[1, 4, 1, 16]` | `[1, 4, PromptLen + 1, 16]` |
| **Decode 步 2** | `[1, 1, D]` | `[1, 4, PromptLen + 1, 16]` | `[1, 4, 1, 16]` | `[1, 4, PromptLen + 2, 16]` |

```mermaid
graph TD
    InputToken["新输入 Token 向量: x [1, 1, D]"] --> Linears["线性投影 W_Q, W_K, W_V"]
    Linears --> Q_curr["q_curr: [1, Heads, 1, HeadDim]"]
    Linears --> K_curr["k_curr: [1, Heads, 1, HeadDim]"]
    Linears --> V_curr["v_curr: [1, Heads, 1, HeadDim]"]

    K_curr --> ConcatK["np.concatenate(axis=2)"]
    V_curr --> ConcatV["np.concatenate(axis=2)"]

    subgraph KVCacheEngine["KVCacheStorage 存储对象"]
        PastK["Past Key Cache: [1, Heads, S_past, HeadDim]"]
        PastV["Past Value Cache: [1, Heads, S_past, HeadDim]"]
    end

    PastK --> ConcatK
    PastV --> ConcatV

    ConcatK --> K_full["K_full: [1, Heads, S_past + 1, HeadDim]"]
    ConcatV --> V_full["V_full: [1, Heads, S_past + 1, HeadDim]"]

    K_full & V_full --> AttentionCore["Scaled Dot-Product Attention"]
    Q_curr --> AttentionCore
    AttentionCore --> Output["输出隐藏向量: [1, 1, D]"]
    
    K_full -.->|更新返回| PastK
    V_full -.->|更新返回| PastV
```

---

## 2. KVCacheStorage 类的物理实现设计

在纯 NumPy/Python 环境中，最简单直观的实现是利用 `np.concatenate` 进行动态拼接。但在工业端侧引擎（如 C++ 端的 MNN、llama.cpp）中，频繁调用 `realloc` 进行数组扩展会导致内存碎片化。

今天我们实现一个带有**预分配内存池 Buffer (Pre-allocated Static Buffer)** 的 `KVCacheStorage` 原型，展示端侧内存优化的真实细节！

---

## 3. 实战演练与完整可运行代码

以下代码实现了带 KV Cache 的 Multi-Head Attention 层，并对比了开启 Cache 前后的逐 Token 生成耗时。

```python
import numpy as np
import time

class StaticKVCache:
    """
    带预分配 Buffer 的端侧 KV Cache 管理类 (避免动态内存申请)
    """
    def __init__(self, max_seq_len: int, num_heads: int, head_dim: int):
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # 预分配连续内存空间 Shape: [Batch=1, NumHeads, MaxSeqLen, HeadDim]
        self.k_buffer = np.zeros((1, num_heads, max_seq_len, head_dim), dtype=np.float32)
        self.v_buffer = np.zeros((1, num_heads, max_seq_len, head_dim), dtype=np.float32)
        
        # 当前已写入的游标位置
        self.seq_len_pointer = 0

    def update(self, k_new: np.ndarray, v_new: np.ndarray):
        """
        k_new, v_new Shape: [1, NumHeads, NewLen, HeadDim]
        NewLen 在 Prefill 时为 PromptLen，在 Decode 时为 1
        """
        new_len = k_new.shape[2]
        start_idx = self.seq_len_pointer
        end_idx = start_idx + new_len
        
        if end_idx > self.max_seq_len:
            raise RuntimeError(f"KV Cache 超过预分配上限 {self.max_seq_len}！")
            
        # 零拷贝填充 (Slice Copy)
        self.k_buffer[:, :, start_idx:end_idx, :] = k_new
        self.v_buffer[:, :, start_idx:end_idx, :] = v_new
        
        self.seq_len_pointer = end_idx
        
        # 返回当前有效长度的全局 K, V 引用 (不包含后续全零部分)
        k_active = self.k_buffer[:, :, :self.seq_len_pointer, :]
        v_active = self.v_buffer[:, :, :self.seq_len_pointer, :]
        return k_active, v_active

    def clear(self):
        self.seq_len_pointer = 0


class CausalAttentionWithCache:
    def __init__(self, d_model=64, num_heads=4):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # 初始化固定权重矩阵
        np.random.seed(42)
        self.W_q = np.random.randn(d_model, d_model) * 0.1
        self.W_k = np.random.randn(d_model, d_model) * 0.1
        self.W_v = np.random.randn(d_model, d_model) * 0.1
        self.W_o = np.random.randn(d_model, d_model) * 0.1

    def forward(self, x: np.ndarray, kv_cache: StaticKVCache = None, use_cache: bool = True):
        """
        x Shape: [1, SeqLen, d_model]
        """
        b, seq_len, _ = x.shape
        
        # 1. 计算 Q, K, V 投影
        q = np.matmul(x, self.W_q).reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = np.matmul(x, self.W_k).reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = np.matmul(x, self.W_v).reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # 2. KV Cache 更新与获取
        if use_cache and kv_cache is not None:
            k_full, v_full = kv_cache.update(k, v)
        else:
            k_full, v_full = k, v
            
        # 3. 计算 Scaled Dot-Product Attention
        # q Shape: [1, Heads, CurrLen, HeadDim]
        # k_full Shape: [1, Heads, TotalLen, HeadDim]
        scores = np.matmul(q, k_full.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        
        # 4. 因果屏蔽 (Causal Mask) 处理
        # 如果是 Prefill 阶段 (seq_len > 1)，需要应用下三角 Mask
        if seq_len > 1:
            mask = np.triu(np.ones((seq_len, k_full.shape[2])), k=1)
            scores = np.where(mask == 1, -1e9, scores)
            
        # 数值稳定 Softmax
        max_scores = np.max(scores, axis=-1, keepdims=True)
        attn_weights = np.exp(scores - max_scores)
        attn_weights /= np.sum(attn_weights, axis=-1, keepdims=True)
        
        # 5. 加权 V 输出: [1, Heads, CurrLen, HeadDim]
        out = np.matmul(attn_weights, v_full)
        out = out.transpose(0, 2, 1, 3).reshape(b, seq_len, self.d_model)
        return np.matmul(out, self.W_o)


# --- 基准测试：有 Cache vs 无 Cache 推理对比 ---
if __name__ == "__main__":
    d_model = 128
    num_heads = 8
    attn_layer = CausalAttentionWithCache(d_model=d_model, num_heads=num_heads)
    
    prompt = np.random.randn(1, 10, d_model) # 初始 10 个 Token
    gen_length = 15
    
    print("=== 测试 1: 开启 KV Cache (增量解码) ===")
    cache = StaticKVCache(max_seq_len=100, num_heads=num_heads, head_dim=d_model//num_heads)
    
    # 1. Prefill 阶段
    t0 = time.perf_counter()
    _ = attn_layer.forward(prompt, kv_cache=cache, use_cache=True)
    t1 = time.perf_counter()
    print(f"Prefill 耗时: {(t1 - t0)*1000:.3f} ms")
    
    # 2. Decode 阶段
    cache_times = []
    curr_input = np.random.randn(1, 1, d_model) # 模拟单 Token
    for i in range(gen_length):
        t_start = time.perf_counter()
        _ = attn_layer.forward(curr_input, kv_cache=cache, use_cache=True)
        t_end = time.perf_counter()
        cache_times.append((t_end - t_start) * 1000)
        curr_input = np.random.randn(1, 1, d_model)

    print("\n=== 测试 2: 不开启 KV Cache (全量重算) ===")
    full_seq = prompt.copy()
    no_cache_times = []
    for i in range(gen_length):
        curr_token = np.random.randn(1, 1, d_model)
        full_seq = np.concatenate([full_seq, curr_token], axis=1) # 长度线性增加
        t_start = time.perf_counter()
        _ = attn_layer.forward(full_seq, use_cache=False)
        t_end = time.perf_counter()
        no_cache_times.append((t_end - t_start) * 1000)

    print("\n=== 耗时对比结果 (单位: ms) ===")
    print("Step | 序列总长度 | 有 Cache 耗时 (ms) | 无 Cache 耗时 (ms)")
    print("-" * 55)
    for i in range(gen_length):
        print(f"{i+1:02d}   |     {10+i+1:2d}     |      {cache_times[i]:.3f}       |      {no_cache_times[i]:.3f}")

    print("\n[结论]: 有 Cache 时单步耗时稳定为常数；无 Cache 时耗时随 Token 数增长剧烈飙升！")
```

---

## 4. 思考与课后练习

### 思考题 1：Sliding Window KV Cache (环形缓冲区)
当序列长度超过 `max_seq_len` 时，预分配 Buffer 会报错溢出。
* **修改练习**：请改写 `StaticKVCache`，将其实现为一个环形队列 (Ring Buffer)。当存储满时，用取模运算 `% max_seq_len` 覆盖最老位置的 Token KV。

### 思考题 2：Quantized KV Cache (INT8 离线量化)
如果我们要给 `StaticKVCache` 增加 INT8 量化功能，在 `update` 时将 FP16 的 $K, V$ 转换为 INT8 保存：
* 需要额外增加保存什么缩放因子（`scale` 和 `zero_point`）？
* 在读取与计算 $Q K^T$ 时，反量化 (Dequantize) 应该放在什么位置进行？

---

> [!TIP]
> **本节小结**：
> 亲手实现 `StaticKVCache` 及其增量接口，标志着你已经跨过了端侧 LLM 算子开发的最重要门槛。预分配连续 Buffer 与指针移位是写底层 C++/CUDA/NEON 核心优化的通用范式。
