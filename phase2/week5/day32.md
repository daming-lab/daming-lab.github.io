# Day 32: GPTQ 算法：基于 Hessian 矩阵的重构

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，**GPTQ（Post-Training Quantization for GPT）** 是大语言模型（LLM）超大规模离线 4-bit 量化的“重型武器”。它展示了离线优化中令人叹为观止的“数学暴力美学”。

今天我们将深入研究 GPTQ 的核心思想：如何利用**二阶泰勒展开与 Hessian 矩阵**，在量化某一个权重产生误差时，让剩余的权重自动“微调补偿”，从而实现 4-bit 量化下几乎无损的语言模型表现。

---

## 1. 错误补偿 (Error Compensation) 的核心逻辑

假设有一个线性层 $Y = X W$。当我们把权重矩阵 $W$ 中的某一个参数 $w_q$ 从 FP16 强行量化为 INT4 时，会产生一个量化误差：

$$\delta w_q = \text{quant}(w_q) - w_q$$

这个单点的误差会导致输出结果产生偏离 $\delta Y = X_{:, q} \cdot \delta w_q$。

```
原始权重行:   [ w_1,   w_2 (量化产生误差!),   w_3,   w_4 ]
                                 |
补偿微调:     [ w_1',  quant(w_2),            w_3',  w_4' ]
              (调整 w_1, w_3, w_4 来抵消 w_2 带来的输出偏差!)
```

**GPTQ 的核心思想**：
> **与其任由量化误差累积，不如在量化第 $q$ 个权重时，主动修改矩阵中尚未量化的其他权重 $(w_{q+1}, w_{q+2}, \dots)$，让它们的数值稍微偏移一点，从而在整体输出上把 $w_q$ 产生的误差“抵消”掉！**

---

## 2. 二阶泰勒展开与 Hessian 矩阵推导

我们希望最小化全层输出的重构均方误差：

$$E = \| X W - X \hat{W} \|_2^2$$

对目标误差函数 $E$ 进行二阶泰勒展开（Taylor Expansion），因为线性层的二阶导数恒定，其 **Hessian 矩阵（海森矩阵）** 表达式为：

$$H = 2 X^T X \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$$

Hessian 矩阵 $H$ 包含了激活特征 $X$ 通道之间的协方差与相互关联信息。

基于 Optimal Brain Quantizer (OBQ) 框架，当第 $q$ 个权重被固定量化为 $\text{quant}(w_q)$ 时，为了使整体 MSE 增加最小，剩余权重 $W_{:, >q}$ 的**最佳更新补偿量 $\Delta W$ 公式**为：

$$\Delta W = - \frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot H^{-1}_{:, q}$$

其中：
- $H^{-1}$ 是 Hessian 矩阵的逆矩阵。
- $[H^{-1}]_{qq}$ 是逆矩阵对角线上第 $q$ 个元素。
- $H^{-1}_{:, q}$ 是逆矩阵的第 $q$ 列向量。

---

## 3. 从 OBQ 到 GPTQ 的三大加速突破

上述 OBQ 公式在数学上极为优雅，但如果在百亿参数的 LLM 上直接运行，复杂度高到令人绝望（量化一个 7B 模型需要数天甚至数周）。GPTQ 提出了三大关键改进，实现了数百倍的加速：

```mermaid
graph TD
    OBQ["OBQ (慢! O(D^3) 复杂度)<br/>逐元素贪婪搜索 + 每次更新全矩阵及重新求逆"] --> Opt1["1. 固定量化顺序 (Arbitrary Order)<br/>所有 Column 共享相同的更新序列"]
    Opt1 --> Opt2["2. Cholesky 分解<br/>预先分解 H^-1 = L · L^T，避免在线求逆"]
    Opt2 --> Opt3["3. 按块/按列延迟更新 (Lazy Batch Update)<br/>以 Block(128列) 为单位加速 GPU GEMM"]
    Opt3 --> GPTQ["GPTQ (快! 1小时量化 70B 模型)"]
```

### 1. 固定量化顺序 (Arbitrary Order)
OBQ 每次都贪婪搜索当前 MSE 最小的权重进行量化，导致不同 Column 的更新顺序完全乱套。GPTQ 证明：**直接按列的自然顺序 $(1, 2, 3, \dots, D)$ 连续量化，精度几乎完全一致！** 这一改动使得所有的 Column 可以共享同一套 Hessian 逆矩阵更新流。

### 2. Cholesky 分解
GPTQ 预先对 Hessian 逆矩阵 $H^{-1}$ 进行 Cholesky 分解：$H^{-1} = L \cdot L^T$（其中 $L$ 为下三角矩阵）。这样就把复杂的矩阵在线求逆简化为了预先计算好的三角矩阵乘法。

### 3. 按块延迟更新 (Lazy Batch / Block-wise Update)
在单列更新时，不需要立刻刷新整个巨型矩阵，而是将 $B=128$ 或 $256$ 列作为一个 Block。在 Block 内部逐列量化并积累更新量，最后**一次性使用 GPU GEMM 矩阵乘法批量更新剩余矩阵**，彻底释放了显卡的并行算力。

---

## 4. 实战演练：手写 Hessian 误差补偿仿真

我们用 Python 手写一个简化版的 Hessian 误差补偿脚本，在 4x4 矩阵上演练逐列量化与剩余权重的微调补偿过程。

```python
import numpy as np

def quantize_scalar_4bit(val: float, scale: float) -> float:
    """ 4-bit 标量量化与反量化 (q_max = 7) """
    q = np.clip(np.round(val / scale), -7, 7)
    return q * scale

def gptq_style_quantization(W: np.ndarray, X: np.ndarray):
    """
    简易版 GPTQ / OBQ 逐列量化与 Hessian 误差补偿
    W Shape: [InDim, OutDim]
    X Shape: [Batch, InDim]
    """
    W_opt = W.copy().astype(np.float64)
    in_dim, out_dim = W.shape
    
    # 1. 计算 Hessian 矩阵 H = 2 * X^T * X 与其逆矩阵 H_inv
    H = 2.0 * np.matmul(X.T, X)
    # 加入对角线阻尼项 (Damp) 防止数值不稳定
    damp = 0.01 * np.mean(np.diag(H))
    H += damp * np.eye(in_dim)
    
    H_inv = np.linalg.inv(H)
    
    # 2. 逐列进行量化与误差补偿
    for i in range(in_dim):
        # 计算当前行的 Scale
        scale = np.max(np.abs(W_opt[i, :])) / 7.0
        if scale == 0: scale = 1e-10
        
        # 遍历输出通道
        for j in range(out_dim):
            w_orig = W_opt[i, j]
            w_quant = quantize_scalar_4bit(w_orig, scale)
            
            # 计算单点量化残差 err
            err = w_quant - w_orig
            
            # 写入量化后的数值
            W_opt[i, j] = w_quant
            
            # 3. 利用 Hessian 逆矩阵补偿后续尚未量化的行 (i+1 到 in_dim)
            if i + 1 < in_dim:
                # 补偿公式: delta_w = - err / H_inv[i,i] * H_inv[i+1:, i]
                h_diag = H_inv[i, i]
                h_col = H_inv[i+1:, i]
                compensation = - (err / h_diag) * h_col
                W_opt[i+1:, j] += compensation

    return W_opt

if __name__ == "__main__":
    np.random.seed(42)
    b_size, in_dim, out_dim = 16, 4, 4
    
    X = np.random.normal(0, 1.0, size=(b_size, in_dim))
    W = np.random.normal(0, 0.5, size=(in_dim, out_dim))
    
    Y_true = np.matmul(X, W)
    
    # 1. 普通 4-bit 量化 (无 Hessian 补偿)
    scale_naive = np.max(np.abs(W), axis=1, keepdims=True) / 7.0
    W_naive = np.clip(np.round(W / scale_naive), -7, 7) * scale_naive
    Y_naive = np.matmul(X, W_naive)
    mse_naive = np.mean((Y_true - Y_naive)**2)
    
    # 2. GPTQ 风格带 Hessian 补偿的 4-bit 量化
    W_gptq = gptq_style_quantization(W, X)
    Y_gptq = np.matmul(X, W_gptq)
    mse_gptq = np.mean((Y_true - Y_gptq)**2)
    
    print("=== Hessian 误差补偿 (GPTQ 逻辑) 对比实验 ===")
    print(f"1. 普通 4-bit 独立量化 | 输出 MSE 误差: {mse_naive:.6f}")
    print(f"2. Hessian 误差补偿量化 | 输出 MSE 误差: {mse_gptq:.6f}")
    print(f"\n[结论]: 通过 Hessian 逆矩阵对剩余权重进行微调补偿，输出重建 MSE 下滑了 {mse_naive/mse_gptq:.1f} 倍！")
```

---

## 5. 思考与课后练习

### 思考题 1：Hessian 阻尼项 (Damp) 的作用
在计算 Hessian 逆矩阵 $H^{-1} = (2 X^T X + \lambda I)^{-1}$ 时，通常会在对角线上加上一个占对角线均值 1% 的阻尼项 $\lambda I$。
* 思考：如果没有这个阻尼项，当校准集中某些特征通道线性相关（矩阵奇异）时，会引发什么严重的数值溢出问题？

### 思考题 2：GPTQ 模型在端侧的反量化开销
GPTQ 导出的模型权重格式通常为 `Q4_0` 或 `GPTQ-4bit`。在端侧 GPU（如 Metal / OpenCL）运行矩阵乘法时：
* 为什么必须在 Shader / Kernel 内部动态将 4-bit 解包并乘以 Scale，再进行 FP16 浮点乘加？

---

> [!IMPORTANT]
> **本节小结**：
> GPTQ 的核心精髓在于利用 **Hessian 矩阵二阶导数信息**，在量化某参数时主动修改其他剩余参数进行“误差抵消”，并结合 **Cholesky 分解与 Block 批量更新** 实现了离线量化的高效求解。
