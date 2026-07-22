# Day 30: SmoothQuant：激活值的“乾坤大挪移”

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，**SmoothQuant**（由 MIT 与 NVIDIA 于 2022 年联合提出）是破解大语言模型（LLM） **W8A8（权重 8-bit + 激活 8-bit）全量化** 的划时代算法。

今天我们将深入推导 SmoothQuant 的**数学等价变换公式**，看它如何巧用“乾坤大挪移”，把激活层难量化的离群尖刺平滑转移给权重层，从而实现在移动端以极致 8-bit 算力运行百亿 LLM。

---

## 1. 核心痛点：激活层的“系统性尖刺 (Activation Spikes)”

在 6.7B 以上的大语言模型（如 Llama-2-7B, Qwen-2.5-7B）中，研究人员发现了一个令人头疼的现象：

1. **激活层 $X$ 的极度不均匀**：在特征通道（Channels）维度上，存在少部分**固定的“尖刺通道 (Spikes)”**，其数值比其他正常通道高出 $100 \sim 1000$ 倍（例如正常值为 0.5，尖刺高达 150.0）。
2. **硬件维度的死结**：正如 Day 29 所述，为了保持端侧 GEMM 矩阵乘法的硬件矢量化加速，激活值 $X$ **无法进行 Per-Channel 量化**，只能做 Per-Tensor 或 Per-Token 量化。这导致尖刺把整个激活张量的 Scale 毁掉，使 W8A8 激活量化精度直接崩溃。
3. **权重的优良特性**：与此同时，权重矩阵 $W$ 的分布极其平滑均匀，且 $W$ 天然支持 Per-Channel 量化！

```
激活值 X (难量化! 存在巨大尖刺):   [ 0.2,  0.5,  180.0 (尖刺!),  0.1 ]
权重 matrix W (易量化! 平滑均匀):  [ 0.05, 0.08, -0.04,          0.02 ]
```

---

## 2. 数学等价变换原理 (Mathematical Migration)

既然激活值 $X$ 的离群点很难量化，而权重 $W$ 很容易量化，**我们能否通过数学缩放，把 $X$ 上的“尖刺”转移一部分给 $W$？**

### 2.1 矩阵乘法平移公式

利用对角矩阵（Diagonal Matrix）的倒数性质，对于矩阵乘法 $Y = X \cdot W$，我们在中间强行插入一个正数对角缩放矩阵 $\text{diag}(s)$：

$$Y = X \cdot W = \left( X \cdot \text{diag}(s)^{-1} \right) \cdot \left( \text{diag}(s) \cdot W \right) = \hat{X} \cdot \hat{W}$$

其中 $s = (s_1, s_2, \dots, s_{C_{\text{in}}})$ 是按通道计算的平滑因子向量。

```mermaid
graph LR
    X["原始激活 X (包含 180.0 尖刺)"] --> DivS["除以平滑因子 s"]
    DivS --> X_hat["平滑激活 X_hat (数值缩小到 18.0)"]

    W["原始权重 W (平滑均匀)"] --> MulS["乘以平滑因子 s"]
    MulS --> W_hat["吸收尖刺权重 W_hat (在承受范围内)"]

    X_hat & W_hat --> Matmul["GEMM 矩阵乘法 X_hat · W_hat"]
    Matmul --> Y["输出结果 Y (与原始 X·W 完全数学等价!)"]
```

---

### 2.2 最佳平滑因子 $s_j$ 的推导

我们希望平滑后的激活值 $\hat{X}_j = X_j / s_j$ 与平滑后的权重 $\hat{W}_j = s_j \cdot W_j$ 在第 $j$ 个通道上的最大值相等或相近，从而使两者的量化难度达到平衡。

引入迁移控制超参数 $\alpha \in [0, 1]$：

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}, \quad j \in [1, C_{\text{in}}]$$

- **$\alpha = 1.0$**：将激活值的峰值**完全转移**给权重（激活值变得极易量化，但权重吸收了全部尖刺）。
- **$\alpha = 0.0$**：不做任何转移（退化为原始状态）。
- **$\alpha = 0.5$（默认推荐值）**：将激活值与权重的量化难度**均等分摊**，让两者的最大值达到完美的黄金平衡！

---

## 3. 端侧推理落地的“无痛融合”

SmoothQuant 最精妙的工程设计在于：**它不需要在端侧推理时增加任何额外的矩阵乘法算子！**

1. **离线重构权重**：在部署模型前，直接在服务器侧计算好 $\hat{W} = \text{diag}(s) \cdot W$，并将 $\hat{W}$ 进行 INT8 Per-Channel 量化保存到模型文件。
2. **在线算子融合**：在移动端推理时，激活值的缩放 $\hat{X} = X \cdot \text{diag}(s)^{-1}$ 可以**直接融合进上一个 LayerNorm / RMSNorm 的权重**中：

$$\text{LayerNorm}_{\text{new}}(x) = \frac{\text{LayerNorm}(x)}{s}$$

> [!TIP]
> **零延迟开销**：
> 在端侧推理过程中，完全没有额外的计算延时，仅靠修改 LayerNorm 参数就将激活值尖刺给平滑掉了，顺利实现了 LLM 的 **W8A8 全量化** 硬件加速！

---

## 4. 实战演练：手写 SmoothQuant 变换与 W8A8 测试

我们用 Python 代码模拟 SmoothQuant 的变换过程，验证其在解决激活尖刺时的 W8A8 重建精度提升。

```python
import numpy as np

def quantize_int8(tensor: np.ndarray, per_channel: bool = False, axis: int = 0):
    """ INT8 对称量化仿真 """
    q_max = 127
    if per_channel:
        axes = tuple(i for i in range(tensor.ndim) if i != axis)
        scale = np.max(np.abs(tensor), axis=axes, keepdims=True) / q_max
        scale[scale == 0] = 1e-10
    else:
        scale = np.max(np.abs(tensor)) / q_max
        scale = max(scale, 1e-10)
        
    q = np.clip(np.round(tensor / scale), -q_max, q_max).astype(np.int8)
    dequant = q.astype(np.float32) * scale
    return dequant

def apply_smooth_quant(X: np.ndarray, W: np.ndarray, alpha: float = 0.5):
    """
    SmoothQuant 变换: s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
    X Shape: [Batch, InDim]
    W Shape: [InDim, OutDim]
    """
    # 1. 沿 Batch 轴求激活值每通道的最大值: [InDim]
    max_X = np.max(np.abs(X), axis=0)
    # 2. 沿 OutDim 轴求权重每通道的最大值: [InDim]
    max_W = np.max(np.abs(W), axis=1)
    
    # 3. 计算平滑向量 s: [InDim]
    s = (np.power(max_X, alpha) / (np.power(max_W, 1.0 - alpha) + 1e-5))
    s = np.clip(s, 1e-5, None) # 避免除零
    
    # 4. 激活值除以 s，权重乘以 s
    X_hat = X / s
    W_hat = W * s[:, np.newaxis]
    return X_hat, W_hat, s

if __name__ == "__main__":
    np.random.seed(42)
    b_size, in_dim, out_dim = 16, 128, 256
    
    # 模拟输入激活 X (带有系统性尖刺: Channel 5 的数值高达 150.0)
    X = np.random.normal(0, 0.5, size=(b_size, in_dim)).astype(np.float32)
    X[:, 5] *= 300.0 # 破坏性的尖刺通道!
    
    # 模拟平滑分布的权重 W
    W = np.random.normal(0, 0.05, size=(in_dim, out_dim)).astype(np.float32)
    
    # 黄金标准真实输出 Y_true
    Y_true = np.matmul(X, W)
    
    # === 实验 1: 未使用 SmoothQuant，直接进行 W8A8 量化 ===
    # (激活值用 Per-Tensor INT8, 权重用 Per-Channel INT8)
    X_q1 = quantize_int8(X, per_channel=False)
    W_q1 = quantize_int8(W, per_channel=True, axis=1)
    Y_pred1 = np.matmul(X_q1, W_q1)
    mse1 = np.mean((Y_true - Y_pred1)**2)
    
    # === 实验 2: 使用 SmoothQuant (alpha=0.5) 变换后再做 W8A8 量化 ===
    X_hat, W_hat, s = apply_smooth_quant(X, W, alpha=0.5)
    X_q2 = quantize_int8(X_hat, per_channel=False)
    W_q2 = quantize_int8(W_hat, per_channel=True, axis=1)
    Y_pred2 = np.matmul(X_q2, W_q2)
    mse2 = np.mean((Y_true - Y_pred2)**2)
    
    print("=== SmoothQuant 突破 W8A8 激活量化瓶颈实验 ===")
    print(f"1. 未使用 SmoothQuant 直接 W8A8 | 矩阵乘法 MSE 误差: {mse1:.4f}")
    print(f"2. 使用 SmoothQuant (alpha=0.5) | 矩阵乘法 MSE 误差: {mse2:.4f}")
    print(f"\n[结论]: SmoothQuant 将 W8A8 的重建 MSE 降低了 {mse1/mse2:.1f} 倍！打破了激活尖刺对 8-bit 量化的破坏。")
```

---

## 5. 思考与课后练习

### 思考题 1：超参数 $\alpha$ 的消融试验
* 请在上述代码中尝试修改 $\alpha = 0.1, 0.5, 0.9$。
* 观察并记录不同 $\alpha$ 下 $X_{\text{hat}}$ 与 $W_{\text{hat}}$ 最大值的变化趋势，解释为什么 $\alpha=0.5$ 通常是最佳黄金折衷点。

### 思考题 2：SmoothQuant 与 GQA 架构的搭配
在现代 GQA (Grouped-Query Attention) 大模型中，Key/Value 头的数量少于 Query 头。
* 在计算 KV Cache 的 SmoothQuant 变换时，平滑系数 $s$ 如何跨 Head 进行统一？

---

> [!IMPORTANT]
> **本节小结**：
> SmoothQuant 的精髓在于利用数学等价变换 $Y = (X s^{-1}) (s W)$，将端侧原本无法处理的激活尖刺“平移”到权重上。掌握这一思想是理解现代 LLM W8A8 全量化的核心钥匙。
