# Day 31: AWQ 算法：保护最重要的 1% 权重

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，**AWQ（Activation-aware Weight Quantization，激活感知权重量化）** 是目前端侧移动端大模型（如运行在 iPhone、Android 手机上的 4-bit 语言模型）使用最广泛、效果最好的量化算法之一。

今天我们将深入研究 AWQ 的核心洞察：为什么只保护模型中 **1% 的显着权重** 就能防止 4-bit 量化精度坍塌，以及 AWQ 如何通过**按通道保护缩放（Scaling Protection）**实现纯 4-bit 规整量化。

---

## 1. 核心洞察：并不是所有权重都同等重要

在将 7B / 13B 大模型从 FP16（体积 14GB）压缩到 4-bit（体积 3.5GB）时，如果使用普通的最近取整（RTN - Round-To-Nearest）线性量化，模型的困惑度（PPL）会飙升，回答变得语无伦次。

MIT 韩松团队于 2023 年提出了 **AWQ 算法**，发现了一个极其关键的现象：

1. **显着权重 (Salient Weights)**：大模型中只有 **0.1% ~ 1% 的少数关键权重** 决定了模型的语言理解与输出质量。只要这 1% 的权重精度得到保护，其余 99% 的权重即使粗暴量化，模型性能也不会崩塌！
2. **打破传统误区**：过去人们以为“权重自身的绝对值 $|W|$ 越大越重要”。AWQ 实验证明：**权重的绝对值大小与重要性毫无关系！**
3. **真正的识别标准**：**权重的显着性取决于它所处理的“激活值通道幅度 (Activation Magnitude)”！** 即观察校准集中激活特征 $X$ 哪个通道的数值最大，该通道对应的权重列就是必须保护的“黄金权重”。

```
激活特征图 X 均值:  [ 0.1,   0.2,   85.0 (大激活通道!),   0.05 ]
                        |      |             |                |
权重矩阵 W 映射列:  [ Col 0  Col 1      Col 2 (显着列!)     Col 3 ]
                                             ^
                                  AWQ 重点保护这 1% 的权重!
```

---

## 2. AWQ 保护机制：按通道等价缩放 (Scaling Protection)

发现显着权重后，如何进行保护？

### 为什么不能采用“混合精度（FP16 + INT4）”？
如果将 1% 的显着权重保留为 FP16，其余 99% 存为 INT4，在硬件算子执行时会导致内存地址非连续、指令分支跳转，严重破坏 NPU/GPU 的 SIMD 矢量化并行，导致**推理速度反而变慢 2~3 倍**。

### AWQ 的等价缩放魔法
AWQ 坚持**全量权重统一存储为纯 4-bit 格式**。它的保护方法是在量化前，给显着权重乘以一个大于 1 的保护缩放系数 $S > 1$：

$$W' = W \cdot \text{diag}(S), \quad X' = X \cdot \text{diag}(S)^{-1}$$

```mermaid
graph TD
    W_salient["显着权重列 W_col (重要!)"] --> MulS["乘以保护系数 S (如 S=2.0)"]
    MulS --> W_scaled["放大后的权重 W_scaled"]
    W_scaled --> Quant4bit["4-bit 线性量化与取整"]
    Quant4bit --> Dequant4bit["反量化为 FP16"]
    Dequant4bit --> DivS["除以保护系数 S 还原"]
    DivS --> Output["显着权重的相对量化误差缩减为 1/S !"]
```

### 为什么放大 $S$ 倍能降低量化误差？
假设 4-bit 量化的绝对取整误差在整数刻度上约为 $\pm 0.5$：

1. 未放大的权重 $W$，量化再反量化后的**相对误差**为：
   $$\text{Relative Error} = \frac{\text{Absolute Error}}{W}$$
2. 放大 $S$ 倍后的权重 $W \cdot S$，在量化后反量化，再除以 $S$ 还原：
   $$\text{Relative Error}_{\text{AWQ}} = \frac{\text{Absolute Error}}{W \cdot S} = \frac{1}{S} \cdot \text{Relative Error}$$

> [!TIP]
> **相对误差缩减**：
> 通过乘以 $S$ 倍，显着权重的**相对量化误差直接缩小为原来的 $1/S$**！相当于用数学手段为这 1% 的关键权重争取到了更高的有效精度。

---

## 3. AWQ 的网格搜索优化目标

缩放系数 $S$ 并不是越大越好。如果 $S$ 过大，虽然保护了显着通道，但会导致同张量内其他非显着通道的 Scale 被拉大，增加其他通道的量化噪声。

AWQ 通过在校准集上进行轻量级的**网格搜索（Grid Search）**，寻找使全层输出 MSE 最小的最佳 $S^*$：

$$S^* = \arg\min_S \left\| X W - \left( \text{Dequant4bit}(\text{Quant4bit}(W \cdot \text{diag}(S))) \cdot \text{diag}(S)^{-1} \right) X \right\|_2^2$$

为了简化搜索空间，AWQ 将 $S$ 参数化为：

$$S = \mathbf{S}_X^{\gamma}, \quad \mathbf{S}_X = \text{mean}(|X|, \text{axis}=0)$$

只需在 $\gamma \in [0, 1]$ 之间进行 10~20 次网格搜索，即可在几分钟内完成一个 7B 大模型的全量 AWQ 4-bit 量化！

---

## 4. 实战演练：手写 AWQ 激活感知保护仿真

我们用 Python 模拟 AWQ 识别显着通道并应用保护缩放的过程，对比普通 4-bit RTN 量化与 AWQ 4-bit 在特征输出上的重建 MSE。

```python
import numpy as np

def quantize_dequantize_4bit(w: np.ndarray, per_channel: bool = True):
    """ 4-bit 逐通道对称量化与反量化仿真 (q_max = 7) """
    q_max = 7 # 4-bit signed: [-7, 7]
    axes = tuple(i for i in range(w.ndim) if i != 0)
    
    scale = np.max(np.abs(w), axis=axes, keepdims=True) / q_max
    scale[scale == 0] = 1e-10
    
    q = np.clip(np.round(w / scale), -q_max, q_max)
    w_dequant = q * scale
    return w_dequant

def awq_protection_simulation(X: np.ndarray, W: np.ndarray, gamma: float = 0.5):
    """
    AWQ 激活感知保护缩放
    X Shape: [Batch, InDim]
    W Shape: [InDim, OutDim]
    """
    # 1. 统计激活值的通道平均幅度
    s_x = np.mean(np.abs(X), axis=0) # [InDim]
    
    # 2. 构造保护缩放向量 S = s_x ^ gamma
    S = np.power(s_x, gamma)
    S = np.clip(S, 1.0, None) # 保护系数 >= 1.0
    
    # 3. 权重应用缩放 W_protected = W * S (广播到每一列)
    W_protected = W * S[:, np.newaxis]
    
    # 4. 4-bit 量化与反量化
    W_dequant_protected = quantize_dequantize_4bit(W_protected)
    
    # 5. 除以 S 还原权重
    W_awq = W_dequant_protected / S[:, np.newaxis]
    return W_awq, S

if __name__ == "__main__":
    np.random.seed(42)
    b_size, in_dim, out_dim = 32, 128, 256
    
    # 模拟输入激活 X，其中 Channel 10 的激活幅度极其巨大 (显着通道)
    X = np.random.normal(0, 0.5, size=(b_size, in_dim)).astype(np.float32)
    X[:, 10] *= 100.0 # 显着通道!
    
    # 模拟权重 W
    W = np.random.normal(0, 0.05, size=(in_dim, out_dim)).astype(np.float32)
    
    # 真实矩阵乘法输出 Y_true
    Y_true = np.matmul(X, W)
    
    # 1. 朴素 4-bit RTN (Round-To-Nearest) 量化
    W_rtn_dequant = quantize_dequantize_4bit(W)
    Y_rtn = np.matmul(X, W_rtn_dequant)
    mse_rtn = np.mean((Y_true - Y_rtn)**2)
    
    # 2. AWQ 激活感知保护 4-bit 量化
    W_awq_dequant, S_vec = awq_protection_simulation(X, W, gamma=0.6)
    Y_awq = np.matmul(X, W_awq_dequant)
    mse_awq = np.mean((Y_true - Y_awq)**2)
    
    print("=== AWQ 4-bit 激活感知保护量化对比实验 ===")
    print(f"1. 朴素 4-bit RTN 量化 | 输出重建 MSE 误差: {mse_rtn:.4f}")
    print(f"2. AWQ 保护 4-bit 量化 | 输出重建 MSE 误差: {mse_awq:.4f}")
    print(f"\n[结论]: AWQ 在保持纯 4-bit 格式下，通过保护显着通道，将 4-bit 模型输出 MSE 降低了 {mse_rtn/mse_awq:.1f} 倍！")
```

---

## 5. 思考与课后练习

### 思考题 1：AWQ 与 GPTQ 的理论范式差异
AWQ 采用的是基于激活幅度的保护缩放（Scale Protection），而下文的 GPTQ 采用的是基于 Hessian 矩阵的二阶误差补偿（Error Compensation）。
* 思考：为什么 AWQ 在面对没见过的分布（Out-of-domain Prompt）时，通常比 GPTQ 表现出更好的泛化泛化鲁棒性？

### 思考题 2：AWQ 组大小 (Group Size) 选择
在端侧部署 AWQ 时，通常会看到 `Q4_K_M` 或 `AWQ-INT4-g128` 等配置。
* 比较 `Group Size = 64` 与 `Group Size = 128` 在模型存储体积与推理 PPL 上的平衡关系。

---

> [!NOTE]
> **本节小结**：
> AWQ 的核心创新在于**“用激活幅值识别显着权重，用等价缩放保护显着通道”**。它摒弃了繁琐的二阶梯度求解，以极小的开销让 4-bit 端侧大模型达到了接近 FP16 的生成水平。
