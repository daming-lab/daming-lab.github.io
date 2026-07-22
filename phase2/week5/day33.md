# Day 33: INT4 与 NF4 特效存储

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，将大模型压缩到 **4-bit** 是实现手机端侧本地运行（Local LLM）的决定性门槛。

今天我们将探究 4-bit 量化中的两大核心技术：物理层面如何将 2 个 4-bit 整数打包进 1 个 Byte 的 **位打包 (Bit-Packing)**，以及 QLoRA 论文中提出的信息论最优格式 **NF4 (NormalFloat 4)**。

---

## 1. INT4 的物理位打包 (Bit-Packing) 原理

现代计算机体系结构（x86 / ARM）的最小内存寻址单位是 **1 个 Byte (8 bits)**。底层硬件并不存在原生 4-bit 的独立内存类型。

为了真正释放 4-bit 的内存缩减优势，我们必须在二进制层面将 **2 个 4-bit 整数打包存储在 1 个 `uint8` 字节中**：

```
1 个 uint8 字节 (8 bits):
[  High 4 bits (权重 q1)  |  Low 4 bits (权重 q0)  ]
 7   6   5   4             3   2   1   0
```

### 1.1 打包与解包位运算公式

假设有两个 4-bit 无符号整数 $q_0, q_1 \in [0, 15]$：

- **打包 (Packing)**：
  $$\text{PackedByte} = ((q_1 \ \& \ 0\text{xF}) \ll 4) \mid (q_0 \ \& \ 0\text{xF})$$
- **解包 (Unpacking)**：
  $$q_0 = \text{PackedByte} \ \& \ 0\text{xF}$$
  $$q_1 = (\text{PackedByte} \gg 4) \ \& \ 0\text{xF}$$

> [!NOTE]
> **内存爆炸级缩减**：
> 一个 7B 模型采用 4-bit 打包后，权重文件从 FP16 的 **14 GB** 剧降到 **3.5 GB**！完全可以被一台 8GB/12GB 内存的普通智能手机流畅加载。

---

## 2. NF4 (NormalFloat 4) 信息论突破与 QLoRA 原理

传统的线性 INT4 将 $[-1, 1]$ 区间均匀划分为 16 个固定等距刻度。但 Tim Dettmers 等人在 QLoRA 论文（2023）中指出：

> **预训练神经网络的权重并不符合均匀分布，而是天然符合零均值高斯正态分布 $\mathcal{N}(0, \sigma^2)$！**

如果用均匀的线性刻度去量化正态分布数据，绝大多数刻度落在数据极少的边缘两端（造成浪费），而数据极度密集的中部却只有区区几个刻度（造成极高误差）。

```
正态分布数据 density:          _/\_ (中部极度密集, 两边极度稀疏)
线性 INT4 刻度 (均匀分段):   | | | | | | | | | | | | | | | | (中部刻度严重不足!)
NF4 刻度 (正态分位数分段):   ||||||||  |   |    |      | (中部刻度极密集!)
```

---

### 2.1 NF4 的 16 个非线性刻度查找表 (Look-Up Table)

**NF4 (NormalFloat 4)** 是信息论最优的可分位数量化（Information-theoretically Optimal Quantization）。它要求 16 个 4-bit 编码刻度满足：**每一个刻度桶落在高斯正态分布上的概率完全相同（均为 $1/16 = 6.25\%$）**！

经过标准正态分布 $q_i = \frac{1}{2} (Q_X(p_i) + Q_X(p_{i+1}))$ 积分计算，NF4 的 16 个固定刻度值表如下：

```python
NF4_LUT = [
    -1.000000, -0.696193, -0.525073, -0.394917,
    -0.284441, -0.184773, -0.091050,  0.000000,
     0.079580,  0.160930,  0.246147,  0.337915,
     0.440709,  0.562617,  0.722956,  1.000000
]
```

### 2.2 NF4 量化与反量化流

1. **量化 (Quantize)**：将权重归一化到 $[-1, 1]$ 范围，然后在 `NF4_LUT` 查找表中匹配数值最近的索引 $i \in [0, 15]$，存为 4-bit 索引。
2. **反量化 (Dequantize)**：在端侧 C++ 算子中，直接以 4-bit 索引 $i$ 查找 `NF4_LUT[i]`，再乘以 Scale 即可高精度还原权重！

---

## 3. 实战演练：位打包与 NF4 查找表量化

我们用 Python 编写位打包解包函数，并实现 NF4 查找表量化，对比线性 INT4 与 NF4 对正态分布权重的重构 MSE 误差。

```python
import numpy as np

# NF4 官方 16 个非线性刻度查找表
NF4_LUT = np.array([
    -1.0000000, -0.6961928, -0.5250730, -0.3949170,
    -0.2844414, -0.1847734, -0.0910500,  0.0000000,
     0.0795800,  0.1609300,  0.2461468,  0.3379153,
     0.4407098,  0.5626170,  0.7229560,  1.0000000
], dtype=np.float32)

def pack_int4(q_array: np.ndarray) -> np.ndarray:
    """
    将一维的 4-bit 索引数组 (长度为偶数) 打包为 uint8 字节数组 (长度减半)
    q_array 中的值范围 [0, 15]
    """
    assert len(q_array) % 2 == 0, "数组长度必须为偶数"
    q_low = q_array[0::2] & 0x0F
    q_high = (q_array[1::2] & 0x0F) << 4
    packed = (q_high | q_low).astype(np.uint8)
    return packed

def unpack_int4(packed_array: np.ndarray) -> np.ndarray:
    """
    将 uint8 字节数组解包恢复为 4-bit 索引数组
    """
    q_low = packed_array & 0x0F
    q_high = (packed_array >> 4) & 0x0F
    unpacked = np.empty(len(packed_array) * 2, dtype=np.uint8)
    unpacked[0::2] = q_low
    unpacked[1::2] = q_high
    return unpacked

def quantize_nf4(w: np.ndarray):
    """ NF4 非线性查找表量化 """
    # 逐通道或逐张量缩放归一化到 [-1, 1]
    scale = np.max(np.abs(w))
    if scale == 0: scale = 1e-10
    w_norm = w / scale
    
    # 在 NF4_LUT 中匹配最近的刻度索引 (找到最小绝对差值的索引)
    diffs = np.abs(w_norm[..., np.newaxis] - NF4_LUT) # 广播计算
    indices = np.argmin(diffs, axis=-1).astype(np.uint8)
    
    return indices, scale

def dequantize_nf4(indices: np.ndarray, scale: float) -> np.ndarray:
    """ NF4 查找表反量化 """
    return NF4_LUT[indices] * scale

if __name__ == "__main__":
    np.random.seed(42)
    
    # 1. 测试 INT4 位打包与解包
    original_indices = np.array([3, 15, 0, 7, 12, 1], dtype=np.uint8)
    packed_bytes = pack_int4(original_indices)
    unpacked_indices = unpack_int4(packed_bytes)
    
    print("=== INT4 物理位打包解包测试 ===")
    print(f"原始 4-bit 索引 (6 个) : {original_indices}")
    print(f"打包后的 uint8 字节 (3 个): {packed_bytes} (内存压缩 50%!)")
    print(f"解包恢复的 4-bit 索引    : {unpacked_indices}")
    assert np.array_equal(original_indices, unpacked_indices), "打包解包不匹配!"

    # 2. 对比线性 INT4 vs NF4 重构高斯正态分布权重
    w_gaussian = np.random.normal(0, 0.05, size=(10000,)).astype(np.float32)
    
    # 线性 INT4
    scale_lin = np.max(np.abs(w_gaussian)) / 7.0
    q_lin = np.clip(np.round(w_gaussian / scale_lin), -7, 7)
    dequant_lin = q_lin * scale_lin
    mse_linear = np.mean((w_gaussian - dequant_lin)**2)
    
    # NF4 查找表
    indices_nf4, scale_nf4 = quantize_nf4(w_gaussian)
    dequant_nf4 = dequantize_nf4(indices_nf4, scale_nf4)
    mse_nf4 = np.mean((w_gaussian - dequant_nf4)**2)
    
    print("\n=== 正态分布权重: 线性 INT4 vs NF4 量化精度对比 ===")
    print(f"1. 线性 INT4 重建 MSE 误差: {mse_linear:.6e}")
    print(f"2. NF4 查找表重建 MSE 误差: {mse_nf4:.6e}")
    print(f"\n[结论]: NF4 通过高斯正态分位数非线性桶，将 4-bit 权重量化 MSE 降低了 {mse_linear/mse_nf4:.1f} 倍！")
```

---

## 5. 思考与课后练习

### 思考题 1：NF4 查表在端侧 GPU 算子中的性能
在移动端 GPU（如 Metal / OpenCL）中，利用 `NF4_LUT` 进行解包反量化时：
* 查找表 `NF4_LUT`（只有 16 个 FP32 数值，占用 64 Bytes）非常容易被完全放入 GPU 的 Constant Memory 或 Register 中。
* 思考：这种查找表解包对于极度 Memory-bound 的 Decode 阶段而言，增加了多少计算延迟？

### 思考题 2：Double Quantization (双量化)
QLoRA 论文中除了 NF4，还提出了 **Double Quantization (DQ)**。
* 传统的 Quantization 保存了 FP16 的 Block Scale。Double Quantization 是指对这批 Block Scale 再次进行 FP16 $\to$ FP8 量化。手算：DQ 能为 65B 模型省下多少 MB 显存？

---

> [!TIP]
> **本节小结**：
> 物理 **位打包 (Bit-Packing)** 是 4-bit 存储的落地手段，而 **NF4 (NormalFloat 4)** 是专为神经网络正态分布权重设计的信息论最优格式。两者结合是大模型能够在手机端侧运行的核心技术。
