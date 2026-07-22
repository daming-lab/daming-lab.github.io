# Day 22: 定点数与浮点数存储结构

在 **AI Edge 知识图谱（基于认知图式）** 中，进入 Phase 2 意味着我们需要建立 **同化与优化图式 (Assimilation & Optimization Schema)**。为了将庞大的神经网络“塞进”受限的端侧内存空间，第一步就是要从底层硬件和二进制存储结构出发，理解**浮点数 (Floating-Point)** 与 **定点数 (Fixed-Point / Integer)** 的本质差异与精度对冲逻辑。

---

## 1. IEEE 754 浮点数表示标准剖析

在计算机硬件中，实数通常遵循 IEEE 754 标准进行编码。一个浮点数由三个部分组成：

$$V = (-1)^S \times (1 + M) \times 2^{E - \text{Bias}}$$

- **$S$ (Sign / 符号位)**：1 bit，0 表示正数，1 表示负数。
- **$E$ (Exponent / 指数位/阶码)**：控制数值的动态范围（数量级）。
- **$M$ (Mantissa / 尾数位/小数部分)**：控制数值的精度粒度。
- **$\text{Bias}$ (指数偏置)**：用于表示负指数，公式为 $\text{Bias} = 2^{k-1} - 1$（$k$ 为指数位数）。

```
FP32 (单精度, 32 bits):
[ S(1b) | E E E E E E E E (8bits) | M M M M M M M M M M M M M M M M M M M M M M M (23bits) ]

FP16 (半精度, 16 bits):
[ S(1b) | E E E E E (5bits) | M M M M M M M M M M (10bits) ]

BF16 (Brain Floating-Point, 16 bits):
[ S(1b) | E E E E E E E E (8bits) | M M M M M M M (7bits) ]
```

### 1.1 常见浮点格式特性对比

| 浮点格式 | 符号位 | 指数位 | 尾数位 | 指数偏置 | 最大值 | 最小正数 (规范化) | 精度尾数有效位数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 1 bit | 8 bits | 23 bits | 127 | $\approx 3.40 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | $\approx 7$ 位十进制数 |
| **FP16** | 1 bit | 5 bits | 10 bits | 15 | **$65,504$** | $\approx 6.10 \times 10^{-5}$ | $\approx 3 \sim 4$ 位十进制数 |
| **BF16** | 1 bit | 8 bits | 7 bits | 127 | $\approx 3.39 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | $\approx 2 \sim 3$ 位十进制数 |

> [!WARNING]
> **FP16 的致命弱点**：FP16 的指数位仅有 5 bits，最大表示值为 **65,504**。当神经网络中间激活值大于 65504 时会直接溢出为 `inf`；当数值小于 $6.1 \times 10^{-5}$ 时会直接下溢归零。而 BF16 保持了与 FP32 相同的 8 位指数位，因此在 LLM 大模型微调和训练中获得了极高的青睐。

---

## 2. 定点数 (Fixed-Point) 与整数 (INT8) 的硬件优势

与浮点数复杂的“对阶-尾数相加-规格化”过程不同，**整数/定点数**的表示极其简单：

在硬件层面，**INT8 (8-bit Signed Integer)** 使用补码（Two's Complement）表示，取值范围为：

$$\text{INT8} \in [-128, 127]$$

$$\text{UINT8} \in [0, 255]$$

### 2.1 为什么端侧 AI 芯片（NPU/DSP）极致偏爱 INT8？

1. **晶体管与芯片面积**：计算 INT8 加乘法的硬件电路（ALU）尺寸远小于 FP32 浮点单元，相同芯片面积下可堆叠 4 倍以上的 INT8 乘法累加器 (MAC)。
2. **功耗与能效比 (TOPS/W)**：在 7nm / 5nm 工艺下，一次 INT8 乘法运算消耗的能量大约只有 FP32 乘法运算的 **1/10 ~ 1/20**！对于依靠电池供电的智能手机和 IoT 边缘设备而言至关重要。
3. **内存带宽节约 75%**：从 FP32（4 Bytes）降到 INT8（1 Byte），意味着内存搬运体积直接减少 3/4，极大缓解了后文所述的 Memory-bound 访存瓶颈。

---

## 3. 精度截断对冲与误差累积分析

当我们将高精度的 FP32 权重或激活值强行截断转换为 FP16 或 INT8 时，不可避免会产生 **量化误差 (Quantization Noise)**：

$$e = x_{\text{orig}} - \text{Dequantize}(\text{Quantize}(x_{\text{orig}}))$$

### 误差传递物理效应：
在深层 Transformer 或 CNN 网络中，若单层的平均绝对误差（MAE）为 $\epsilon$，经过 $L$ 层（如 32 层）的矩阵乘法与非线性激活连续传递后，微小的误差会被放大，可能导致注意力 Softmax 概率分布极化或分类 Box 偏移。

---

## 4. 实战演练：浮点数二进制剖析与误差测量

我们编写一个 Python 脚本，通过位操作（Bitwise operation）解析浮点数的二进制结构，并实验评估 FP32 $\to$ FP16 截断带来的误差累积。

```python
import numpy as np
import struct

def float32_to_bin_struct(val: float) -> str:
    """
    解析 FP32 浮点数在二进制下的 32 位结构 (S | E | M)
    """
    # 将 float 打包为 4 字节二进制数据，再解读为 32 位无符号整数
    [packed] = struct.unpack('>I', struct.pack('>f', val))
    binary_str = f"{packed:032b}"
    
    sign = binary_str[0]
    exponent = binary_str[1:9]
    mantissa = binary_str[9:]
    return f"S:{sign} | Exp:{exponent} (Decimal: {int(exponent, 2)}) | Mantissa:{mantissa[:8]}..."

def evaluate_precision_loss():
    """
    评估 FP32 强转 FP16 的数值误差与极端值溢出
    """
    np.random.seed(42)
    # 模拟一个 Transformer 层的权重张量 [1000, 1000]
    fp32_weights = np.random.normal(loc=0.0, scale=1.0, size=(1000, 1000)).astype(np.float32)
    
    # 1. 转换到 FP16
    fp16_weights = fp32_weights.astype(np.float16)
    
    # 2. 转回 FP32 计算重建误差
    reconstructed_fp32 = fp16_weights.astype(np.float32)
    
    mae = np.mean(np.abs(fp32_weights - reconstructed_fp32))
    max_err = np.max(np.abs(fp32_weights - reconstructed_fp32))
    snr = 10 * np.log10(np.mean(fp32_weights**2) / np.mean((fp32_weights - reconstructed_fp32)**2))
    
    print("=== FP32 -> FP16 精度截断评估 ===")
    print(f"  - 平均绝对误差 (MAE) : {mae:.6e}")
    print(f"  - 最大单点误差 (MaxErr): {max_err:.6e}")
    print(f"  - 信噪比 (SNR)        : {snr:.2f} dB")
    
    # 3. 边界溢出测试
    overflow_val = 70000.0 # 超出 FP16 最大值 65504
    fp16_overflow = np.array([overflow_val], dtype=np.float32).astype(np.float16)
    print(f"\n[边界测试] FP32 值 {overflow_val} 强转 FP16 结果: {fp16_overflow[0]} (变成了 Inf!)")

if __name__ == "__main__":
    print("=== IEEE 754 单精度浮点数 (FP32) 二进制剖析 ===")
    val = 3.1415926
    print(f"数值: {val}")
    print(f"二进制结构: {float32_to_bin_struct(val)}\n")
    
    evaluate_precision_loss()
```

---

## 5. 思考与课后练习

### 思考题 1：BF16 精度权衡
在深度学习训练和端侧推理中，BF16 牺牲了 3 bits 的尾数精度换取了更高的指数范围。
* **思考**：对于一个概率高度敏感的 Softmax 输出向量（取值范围在 $[0, 1]$ 内），为什么使用 BF16 可能会比使用 FP16 产生更大的归一化概率偏差？

### 思考题 2：非规范化数 (Denormalized Number) 的“性能陷阱”
当浮点数极度接近 0（指数位全为 0）时，硬件会进入非规范化模式（Denormals）。
* 在移动端 CPU/NPU 算子中，为什么开启 `Flush-to-Zero (FTZ)` 硬件标志位直接将极小浮点数清零能够提升几倍的计算吞吐？

---

> [!TIP]
> **本节小结**：
> 了解 IEEE 754 浮点数组成与 INT8 补码结构，是开启模型量化的基础。端侧工程的本质，就是用可控的“数值精度损失”换取成倍的“芯片算力提升与内存带宽释放”。
