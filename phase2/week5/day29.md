# Day 29: Per-Channel vs Per-Tensor 量化

在 **AI Edge 知识图谱（基于认知图式）** 的 **同化与优化图式** 中，**量化粒度（Quantization Granularity）** 的选择直接决定了模型量化后的表达能力。特别是在卷积神经网络（如 YOLOv8-Nano 车辆缺陷检测模型）与 Transformer 线性层的 INT8 训练后量化（PTQ）中，**Per-Channel（逐通道量化）** 是防止模型 mAP 精度雪崩的第一道防线。

今天我们将从通道间数值方差出发，探究为什么 Per-Channel 在权重量化中不可或缺，以及为什么激活层量化难以做 Per-Channel 的物理原因。

---

## 1. 离群通道 (Outlier Channels) 的破坏性物理图景

在深度神经网络中，权重张量 $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K \times K}$ 由多个卷积核（Convolution Filters）或输出神经元组成。不同 Channel 提取的特征（如边缘、纹理、语义）差异极大，导致**不同通道之间的数值数量级可能相差 10~100 倍**。

```
通道 0 (边框特征):  [-0.1,  0.2, -0.05]   -> 最大绝对值 0.2
通道 1 (背景特征):  [-0.05, 0.08, 0.02]   -> 最大绝对值 0.08
通道 2 (主干特征):  [-48.0, 52.0, -35.0]  -> 离群大数值通道! 最大绝对值 52.0
```

### 1.1 Per-Tensor 量化的致命短板

在 **Per-Tensor（逐张量量化）** 中，整个张量共享一个标量 Scale $S = \frac{52.0}{127} \approx 0.4094$：

- 对于通道 2：$52.0 / 0.4094 = 127$（正确量化）。
- 对于通道 0：数据值在 $[-0.2, 0.2]$ 之间。量化计算 $0.2 / 0.4094 = 0.488 \to \text{round} \to \mathbf{0}$！
- 对于通道 1：数据值在 $[-0.08, 0.08]$ 之间。量化后直接被**强行全部归零（Zeroed-Out）**！

> [!CAUTION]
> **通道消失灾难**：在 Per-Tensor 模式下，包含大数值的少数通道会“吞噬”整个张量的缩放尺码，导致大部分提取微弱特征的小数值通道在量化后直接变成全 0 矩阵，导致 YOLOv8 模型失去对微小划痕等缺陷的检测能力。

---

## 2. Per-Channel 逐通道量化原理解析

**Per-Channel 量化** 为矩阵的每个输出通道（$C_{\text{out}}$）单独计算一组 Scale 和 Zero-Point：

$$S_c = \frac{\max(|W[c, :, :, :] proposal|)}{q_{\text{max}}}, \quad c \in [0, C_{\text{out}}-1]$$

$$q[c, ...] = \text{clamp}\left( \text{round}\left( \frac{W[c, ...] }{S_c} \right), \, -127, \, 127 \right)$$

```mermaid
graph TD
    Weight["卷积/线性层权重 W [C_out, C_in, K, K]"] --> Split["按通道切分 (Channel Splitting)"]
    Split --> C0["Filter 0: Scale_0 = max(|W_0|)/127"]
    Split --> C1["Filter 1: Scale_1 = max(|W_1|)/127"]
    Split --> C2["Filter 2: Scale_2 = max(|W_2|)/127"]

    C0 --> Output["独立向量 Scale 数组: [S_0, S_1, S_2, ... S_Cout]"]
```

### 2.1 存储开销与计算流分析

对于包含 $1024 \times 4096$ 参数的线性层：
- 权重二进制占用：$1024 \times 4096 \times 1\text{ Byte} = 4\text{ MB}$ (INT8)。
- Per-Channel 仅增加了 1024 个 FP32 的 Scale 标量：$1024 \times 4\text{ Bytes} = 4\text{ KB}$。
- **存储开销增加仅 0.1%**，却彻底解决了通道数值拉扯问题！

---

## 3. 为什么激活层 (Activation) 难以做 Per-Channel 量化？

既然 Per-Channel 这么好，为什么激活值 $X$ 通常只做 Per-Tensor 或 Per-Token 量化，而不按通道量化？

我们要观察矩阵乘法 $Y = X \cdot W$ 的维度匹配：

$$X \in \mathbb{R}^{B \times C_{\text{in}}}, \quad W \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$$

1. 权重量化 Per-Channel 沿 **$C_{\text{out}}$ 轴** 切分：$W$ 的每一列使用独立的 $S_W[c]$。在矩阵乘法后，$Y$ 的第 $c$ 列结果只需乘以对应的 $S_W[c]$ 即可完成反量化。
2. 若激活值 $X$ 沿 **$C_{\text{in}}$ 通道轴** 切分：$X$ 的第 $k$ 列拥有一组 $S_X[k]$，而 $W$ 的第 $k$ 行拥有一组 $S_W[k]$。
3. 当计算点积 $Y_{i, j} = \sum_{k} (X_{i, k} \cdot W_{k, j})$ 时，$k$ 是规约求和轴 (Reduction Axis)，**每个项 $X_{i, k} \cdot W_{k, j}$ 的缩放因子 $S_X[k] \cdot S_W[k]$ 在沿 $k$ 累加前各不相同！**
4. 这意味着硬件**无法使用极高效的 INT8 硬件累加器（MAC）直接做求和**，必须在每一步乘法后立刻反量化为 FP32 再求和，完全破坏了点积硬件加速！

---

## 4. 实战演练：Per-Tensor 与 Per-Channel 重建对比

我们编写 Python 脚本，模拟 YOLOv8 卷积核权重在包含离群通道时的 Per-Tensor 与 Per-Channel 量化重建信噪比（SNR）。

```python
import numpy as np

def quantize_per_tensor(w: np.ndarray):
    q_max = 127
    scale = np.max(np.abs(w)) / q_max
    scale = max(scale, 1e-10)
    q_w = np.clip(np.round(w / scale), -q_max, q_max).astype(np.int8)
    dequant_w = q_w.astype(np.float32) * scale
    return dequant_w, scale

def quantize_per_channel(w: np.ndarray, channel_axis: int = 0):
    q_max = 127
    # 计算每个通道的绝对最大值
    axes = tuple(i for i in range(w.ndim) if i != channel_axis)
    max_vals = np.max(np.abs(w), axis=axes, keepdims=True)
    scales = max_vals / q_max
    scales[scales == 0] = 1e-10
    
    q_w = np.clip(np.round(w / scales), -q_max, q_max).astype(np.int8)
    dequant_w = q_w.astype(np.float32) * scales
    return dequant_w, scales

if __name__ == "__main__":
    np.random.seed(42)
    # 模拟 YOLOv8 某个 Conv 层的 4 个 Filter 权重 [OutChannels=4, InChannels=64, K=3, K=3]
    w = np.random.normal(0, 0.05, size=(4, 64, 3, 3)).astype(np.float32)
    
    # 制造 Filter 0 为普通微弱通道，Filter 2 为极大离群通道
    w[0] *= 0.1   # 取值范围 ~[-0.005, 0.005]
    w[2] *= 100.0 # 取值范围 ~[-5.0, 5.0]
    
    # 1. Per-Tensor 量化
    dequant_tensor, s_tensor = quantize_per_tensor(w)
    mse_tensor = np.mean((w - dequant_tensor)**2)
    snr_tensor = 10 * np.log10(np.mean(w**2) / (mse_tensor + 1e-10))
    
    # 观察 Filter 0 在 Per-Tensor 下是否被全清零
    filter0_zeros_ratio = np.mean(dequant_tensor[0] == 0) * 100
    
    # 2. Per-Channel 量化
    dequant_channel, s_channel = quantize_per_channel(w, channel_axis=0)
    mse_channel = np.mean((w - dequant_channel)**2)
    snr_channel = 10 * np.log10(np.mean(w**2) / (mse_channel + 1e-10))
    
    filter0_channel_zeros = np.mean(dequant_channel[0] == 0) * 100
    
    print("=== YOLOv8 卷积层 Per-Tensor vs Per-Channel 量化测试 ===")
    print(f"1. Per-Tensor 模式  | MSE 误差: {mse_tensor:.6e} | SNR 信噪比: {snr_tensor:.2f} dB")
    print(f"   - Filter 0 (微弱通道) 元素归零比例: {filter0_zeros_ratio:.1f}% (极细微特征彻底消失!)")
    
    print(f"\n2. Per-Channel 模式 | MSE 误差: {mse_channel:.6e} | SNR 信噪比: {snr_channel:.2f} dB")
    print(f"   - Filter 0 (微弱通道) 元素归零比例: {filter0_channel_zeros:.1f}% (特征精确保留)")
```

---

## 5. 思考与课后练习

### 思考题 1：NCNN 与 MNN 引擎中 Per-Channel 的算子融合
在 MNN / NCNN 部署 INT8 YOLOv8 时，卷积层的输出乘以 Per-Channel 的 `scales[c]` 经常会与后续的 Bias 加法及 ReLU 激活进行算子融合（Operator Fusion）。
* **思考**：在硬件算子层，如何将 `Scale_c` 直接融合进算子最后一步的常量偏置表项中？

### 思考题 2：GQA 架构下的 Per-Head / Per-Group 粒度
在 Transformer 的 QKV 投影权重中，我们可以按 Header 维度划分 Per-Head 量化。
* 比较 Per-Head 量化与 Per-Channel 量化在 LLM 权重压缩上的异同点。

---

> [!TIP]
> **本节小结**：
> 掌握 **Per-Channel 权重量化** 是保证 CNN 与 LLM 模型 PTQ 训练后量化不溃败的基础。对于权重量化，毫不犹豫地优先开启 Per-Channel。
