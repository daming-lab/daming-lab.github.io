# Day 10: Layer Normalization 归一化逻辑

层归一化（Layer Normalization, LN）是保证深度神经网络（尤其是 Transformer）训练与推理稳定性的“防滑垫”。在端侧部署中，如何高效实现归一化，以及为什么现代大模型几乎全盘转向其变体 `RMSNorm`，是每一位端侧优化工程师都必须理解的知识。

---

## 1. 归一化方法对比：LayerNorm vs BatchNorm

在神经网络中，数据在层与层之间流转时容易出现**内部协变量偏移（Internal Covariate Shift）**，即激活值分布越来越大或发生严重偏移，导致网络难以收敛。归一化旨在将数值强制拉回到合理的分布区间。

```
以输入张量 Shape 为 [Batch (B), SeqLen (S), Channel (C)] 为例：

  [ B, S, C ]
  ┌───┬───┬───┐
B │ █ │ █ │ █ │  ◄─── BatchNorm: 对整个 Batch 内的所有样本在同一个 Channel 上求均值/方差
  ├───┼───┼───┤          (在 NLP 变长文本中表现差，且推理时依赖全局均值/方差历史)
B │ █ │ █ │ █ │
  └───┴───┴───┘
        ▲
        └─────── LayerNorm: 对【同一个样本】在所有 Channel 上求均值/方差
                 (适合变长序列，不依赖其他 Batch，推理与训练的数学行为完全一致)
```

| 归一化类型 | 计算均值与方差的维度 | 适用场景 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **BatchNorm** (BN) | 跨 Batch 维度（即 `[B, H, W]` 轴进行缩减） | 计算机视觉 (CNN) | 依赖 Batch 尺寸，对于变长序列或 Batch 为 1 的自回归推理（端侧生成）极其不便。 |
| **LayerNorm** (LN) | 跨 Feature/Channel 维度（即最后的 `[C]` 轴进行缩减） | 自然语言处理 (Transformer) | 对序列长度不敏感，Batch Size 为 1 时也能完美正常工作，对端侧单句推理极其友好。 |
| **RMSNorm** (RMS) | 仅计算均方根，不减去均值 | 现代 LLM (Llama, Gemma) | 舍弃均值计算，可降低大约 7%~10% 的计算耗时，且完全不损害模型精度。 |

---

## 2. LayerNorm 与 RMSNorm 的数学定义

### 2.1 LayerNorm 公式

对于一个特征向量 $x \in \mathbb{R}^D$（例如 $D = d_{model}$）：

$$y = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

其中：
- **均值** $\mu = \frac{1}{D} \sum_{i=1}^D x_i$
- **方差** $\sigma^2 = \frac{1}{D} \sum_{i=1}^D (x_i - \mu)^2$
- **$\epsilon$ (Epsilon)**：一个极小的常数（如 $10^{-5}$），防止分母方差为 0 导致除零错误。
- **$\gamma, \beta \in \mathbb{R}^D$**：可学习的缩放（Gain）和偏移（Bias）参数，用于在归一化后恢复网络的表达能力。
- **$\odot$**：哈达玛积（Hadamard product，逐元素乘法）。

### 2.2 RMSNorm 公式（现代大模型标配）

学术研究表明，LayerNorm 的成功主要源于**缩放不变性**，而减去均值 $\mu$ 的平移不变性对精度的贡献微乎其微。因此 RMSNorm (Root Mean Square Normalization) 舍弃了均值计算，公式简化为：

$$y = \frac{x}{\text{RMS}(x)} \odot \gamma \quad \text{其中} \quad \text{RMS}(x) = \sqrt{\frac{1}{D} \sum_{i=1}^D x_i^2 + \epsilon}$$

---

## 3. 端侧 AI 部署特殊考量：访存瓶颈与混合精度

### 3.1 访存瓶颈与算子融合 (Kernel Fusion)
从计算量上看，LN 只有极少的加法和乘法，不属于“计算密集型”算子。但从硬件执行角度看，LN 是典型的 **访存密集型 (Memory-Bound)** 算子：
- 计算 $\mu$ 和 $\sigma^2$ 需要将数据从全局显存读取到片上 SRAM（第一趟）。
- 算完统计量后，还要对每个元素减去均值并除以标准差，再写回显存（第二趟）。
- **优化方案**：在 C++ 或 CUDA/NEON 中，通常编写 **算子融合 (Fused Kernel)**，利用寄存器在单个数据通道的读取循环中直接在线计算出累计和与平方和（One-pass 算法，如 Welford 算法），减少内存往返读写。

### 3.2 精度敏感性与量化难题
在模型 INT8 量化中，大部分卷积/矩阵乘法层都可以被量化为 8 位整数。但 **LayerNorm / RMSNorm 通常必须保留在 FP16 或 FP32 精度进行计算**。
- **原因**：当数据分布非常集中时，方差 $\sigma^2$ 可能极其接近 0。如果在低精度的 INT8 中计算，极小的方差可能会直接下溢归零，导致计算除零，或者带来严重的数值抖动破坏输出语义。
- **端侧策略**：使用 **混合精度（Mixed Precision）**。将输入去反量化为 FP16，在片上进行高精度的 LayerNorm 计算，然后再量化回 INT8 输入到下一层。

---

## 4. 实战练习：手写验证 LayerNorm

我们使用 NumPy 来实现一个支持 Batch 的 LayerNorm 和 RMSNorm，并验证其效果。

### 4.1 代码实现

新建或运行包含如下代码的测试脚本：

```python
import numpy as np

def layer_norm(x, gamma, beta, eps=1e-5):
    # 沿着最后一个维度计算均值和方差
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    
    # 归一化并恢复缩放与偏移
    x_norm = (x - mean) / np.sqrt(var + eps)
    return x_norm * gamma + beta

def rms_norm(x, gamma, eps=1e-5):
    # 沿着最后一个维度计算均方根
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    # 归一化并恢复缩放
    return (x / rms) * gamma

# --- 测试与验证分布 ---
np.random.seed(42)
# 模拟特征输入：Shape [2, 1000]，人为加上偏移和缩放
raw_features = np.random.normal(loc=5.0, scale=3.0, size=(2, 1000))

# 初始化学习参数 Gamma (全1) 和 Beta (全0)
gamma = np.ones(1000)
beta = np.zeros(1000)

# 执行归一化
ln_out = layer_norm(raw_features, gamma, beta)
rms_out = rms_norm(raw_features, gamma)

# 打印归一化后的输出特性
print("=== LayerNorm 结果验证 ===")
print(f"输入特征 - 均值: {raw_features.mean():.4f}, 方差: {raw_features.var():.4f}")
print(f"LN输出   - 均值: {ln_out.mean():.4f} (应接近0), 方差: {ln_out.var():.4f} (应接近1)")
print(f"RMS输出  - 均值: {rms_out.mean():.4f}, 均方根值: {np.sqrt(np.mean(rms_out**2)):.4f} (应接近1)")
```

### 4.2 观察数值分布变化

建议有条件的学习者使用 Python 绘图工具（或直接观察均值与方差输出），验证无论输入数据的偏移有多大（如均值为 5，方差为 9），归一化后的数据均值都会重归零，标准差重归 1。

---

## 5. 思考与课后练习

### 思考题 1：为什么自回归（Auto-regressive）推理时 BatchNorm 无法使用？
在端侧 LLM 推理阶段（K-V Cache 机制下），除了首字计算，后续生成新 Token 时，模型是一字一字（Token-by-Token）生成并送入推理的。此时传入的张量的 `SeqLen` 是 1。
* 在这种场景下，如果使用 BatchNorm，对于 `BatchSize=1, SeqLen=1` 的情况，跨样本计算的统计量（均值与方差）还有意义吗？为什么？

### 思考题 2：如何用 C++/NEON 伪代码实现一个单趟 (One-pass) 的 RMSNorm 算子？
* 尝试构思一个循环：读取每个元素，累加平方和，计算得到倒数标准差 $\text{rsqrt} = 1 / \sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}$，然后再写回。
* 这个过程中，如果只读写内存一次，会对 CPU 缓存（L1/L2 Cache）产生什么积极效果？

---

> [!IMPORTANT]
> 记住，在端侧移植模型（如把 PyTorch 的 Transformer 导出为 ONNX 并部署到 MNN/NCNN）时，如果遇到计算结果对不上，**首要排查的对象就是 LayerNorm 的 epsilon 参数是否被修改，或者量化阶段 LN 层的输入是否发生了精度截断**。
