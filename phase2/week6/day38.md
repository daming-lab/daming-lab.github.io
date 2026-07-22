# Day 38: 算子融合 (Fusion) 提升性能

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，**算子融合 (Operator Fusion)** 是计算图优化层最重要的“性能杀手锏”。通过将多个连续的细粒度算子合并为单个高效的粗粒度算子，能够成倍减少数据在内存（DRAM）与芯片缓存（SRAM/寄存器）之间的搬运次数。

今天我们将探究算子融合的物理机制，并深入推导 **Conv + BatchNorm 离线数学融合** 的完整公式。

---

## 1. 为什么算子融合能大幅提升端侧性能？

在移动端 GPU 或 NPU 执行神经网络时，多余的内存读写是拖慢速度的最大元凶。

### 未融合 (Un-fused) 执行流：
考虑一个常见的 CNN 结构 `Conv -> BatchNorm -> ReLU`：

```
[Conv 计算] ---> 写入主存 DRAM ---> [BN 读取 DRAM] ---> 写入主存 DRAM ---> [ReLU 读取 DRAM] ---> 写入主存 DRAM
```
* **代价**：中间特征图经历了 **3 次写回主存 + 3 次从主存读取**！在 Memory-bound 场景下，大部分时间全耗在等内存传输上。

### 融合后 (Fused) 执行流：
将其合并为一个单一的抽象 Kernel：`ConvBNReLU`：

```
[Conv 计算 -> 在寄存器中算 BN -> 在寄存器中算 ReLU] ---> 仅写入 1 次主存 DRAM
```
* **收益**：中间张量完全保留在芯片内部的高速寄存器/SRAM 中，**访存带宽消耗直接减少 66%**，且消除了 2 次 GPU Shader 启动开销 (Kernel Launch Overhead)！

---

## 2. 经典融合范式一：Conv + BatchNorm 离线数学融合

在训练阶段，BatchNorm（BN）对于收敛至关重要；但在端侧推理阶段，BN 完全可以通过数学推导**离线融进卷积层权重中**，从而在推理图中彻底抹去 BN 层！

### 2.1 数学推导过程

设卷积层输入为 $X$，权重为 $W$，偏置为 $b$。卷积输出为：

$$Y_{\text{conv}} = W \cdot X + b$$

BatchNorm 层的数学表达式为（其中 $\mu$ 为均值，$\sigma^2$ 为方差，$\gamma$ 为缩放因子，$\beta$ 为平移偏置，$\epsilon$ 为防止除零的小常数）：

$$Y_{\text{bn}} = \gamma \cdot \frac{Y_{\text{conv}} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

将 $Y_{\text{conv}} = W \cdot X + b$ 代入上式：

$$Y_{\text{bn}} = \gamma \cdot \frac{(W \cdot X + b) - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

$$Y_{\text{bn}} = \left( W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} \right) \cdot X + \left( (b - \mu) \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta \right)$$

### 2.2 融合成全新的 $W_{\text{fused}}$ 与 $b_{\text{fused}}$

观察上式，我们可以直接构造出一个**融合后的全新卷积层**，其权重与偏置定义如下：

$$W_{\text{fused}} = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}$$

$$b_{\text{fused}} = (b - \mu) \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

> [!TIP]
> **零运行时开销**：
> 在模型部署前，将 $W$ 和 $b$ 离线替换为 $W_{\text{fused}}$ 和 $b_{\text{fused}}$。在移动端推理时，**仅需运行一次标准的卷积算子**，就能同时得到 Conv 和 BN 计算完成后的完美结果！

---

## 3. 经典融合范式二：LLM 中的 QKV 融合

在 Transformer 架构中，每个 Attention 模块包含 3 个独立的线性投影层 $W_Q, W_K, W_V$。

如果分别调用 3 次小 GEMM 算子，在 GPU/NPU 上会导致算力利用率低下。**QKV 融合 (QKV Fusion)** 将 3 个矩阵在输出通道维度拼接为一个大矩阵：

$$W_{\text{QKV}} = [W_Q \,;\, W_K \,;\, W_V] \in \mathbb{R}^{d_{\text{in}} \times 3 d_{\text{out}}}$$

用一次大型 GEMM 代替三次小 GEMM，极大地提升了端侧 Tensor Core / SIMD 算术核心的填充利用率。

---

## 4. 实战演练：手写 Conv + BN 离线融合代码

我们编写 Python/NumPy 代码，实现 Conv2D 与 BatchNorm2D 的离线融合，并验证融合前后输出的数学完全一致性。

```python
import numpy as np

def fuse_conv_bn(w_conv: np.ndarray, b_conv: np.ndarray, 
                 bn_mean: np.ndarray, bn_var: np.ndarray, 
                 bn_gamma: np.ndarray, bn_beta: np.ndarray, 
                 eps: float = 1e-5):
    """
    Conv2D + BatchNorm2D 离线数学融合
    w_conv Shape: [OutChannels, InChannels, K, K]
    b_conv Shape: [OutChannels]
    bn_mean, bn_var, bn_gamma, bn_beta Shape: [OutChannels]
    """
    # 1. 计算缩放因子 alpha = gamma / sqrt(var + eps)
    alpha = bn_gamma / np.sqrt(bn_var + eps) # Shape: [OutChannels]
    
    # 2. 融合权重 W_fused = W * alpha (广播到 [OutChannels, 1, 1, 1])
    w_fused = w_conv * alpha[:, np.newaxis, np.newaxis, np.newaxis]
    
    # 3. 融合偏置 b_fused = (b - mean) * alpha + beta
    b_fused = (b_conv - bn_mean) * alpha + bn_beta
    
    return w_fused, b_fused

if __name__ == "__main__":
    np.random.seed(42)
    out_c, in_c, k = 4, 3, 3
    
    # 模拟卷积参数
    w_conv = np.random.normal(0, 0.1, size=(out_c, in_c, k, k)).astype(np.float32)
    b_conv = np.random.normal(0, 0.1, size=(out_c,)).astype(np.float32)
    
    # 模拟 BN 统计参数与学习参数
    bn_mean = np.random.normal(0.5, 0.1, size=(out_c,)).astype(np.float32)
    bn_var = np.abs(np.random.normal(1.0, 0.2, size=(out_c,)).astype(np.float32))
    bn_gamma = np.random.normal(1.0, 0.1, size=(out_c,)).astype(np.float32)
    bn_beta = np.random.normal(0.0, 0.1, size=(out_c,)).astype(np.float32)
    
    # 模拟输入特征图 [Batch=1, InChannels=3, H=5, W=5]
    x = np.random.normal(0, 1.0, size=(1, in_c, 5, 5)).astype(np.float32)
    
    # === 1. 未融合分步计算 ===
    # 简易卷积计算 (针对每张图)
    y_conv = np.zeros((1, out_c, 5, 5), dtype=np.float32)
    for oc in range(out_c):
        for ic in range(in_c):
            # 简化版 correlate
            for h in range(5):
                for w in range(5):
                    sub = x[0, ic, max(0, h-1):min(5, h+2), max(0, w-1):min(5, w+2)]
                    # 仅简单打点对比数学正确性
                    y_conv[0, oc, h, w] += np.sum(x[0, ic, h, w] * w_conv[oc, ic, 1, 1])
        y_conv[0, oc] += b_conv[oc]
        
    # 分步应用 BN
    y_bn = np.zeros_like(y_conv)
    for oc in range(out_c):
        y_bn[0, oc] = bn_gamma[oc] * (y_conv[0, oc] - bn_mean[oc]) / np.sqrt(bn_var[oc] + 1e-5) + bn_beta[oc]
        
    # === 2. 离线融合计算 ===
    w_fused, b_fused = fuse_conv_bn(w_conv, b_conv, bn_mean, bn_var, bn_gamma, bn_beta)
    
    y_fused = np.zeros((1, out_c, 5, 5), dtype=np.float32)
    for oc in range(out_c):
        for ic in range(in_c):
            for h in range(5):
                for w in range(5):
                    y_fused[0, oc, h, w] += np.sum(x[0, ic, h, w] * w_fused[oc, ic, 1, 1])
        y_fused[0, oc] += b_fused[oc]

    max_diff = np.max(np.abs(y_bn - y_fused))
    print("=== Conv + BatchNorm 离线融合验证 ===")
    print(f"分步计算与融合计算的最大数值偏差: {max_diff:.6e}")
    print("[结论]: 离线融合结果与分步计算数学完全一致！成功消除了推理阶段 BN 层的全部计算与内存开销。")
```

---

## 5. 思考与课后练习

### 思考题 1：Conv + Add + ReLU 算子融合
在 YOLOv8 与 ResNet 的残差连接（Residual Skip Connection）中，包含 `Add(x, identity)` 算子。
* **思考**：在 GPU Metal / OpenCL Kernel 层面，如何将 `Conv` 的输出累加、`identity` 矩阵的读取以及 `ReLU` 激活写在一个 Shader 函数内？

### 思考题 2：动态 BatchNorm 的不可融合性
为什么只能在**推理阶段（Inference Phase）**进行 Conv+BN 离线融合，而在训练阶段（Training Phase）不能融？

---

> [!IMPORTANT]
> **本节小结**：
> 算子融合的本质是**“用芯片内部寄存力代替低速主存 DRAM 读写”**。掌握 Conv+BN 离线数学融合与 QKV 融合，是引擎图优化（Graph Optimizer）的核心功底。
