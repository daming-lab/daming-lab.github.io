# Day 23: 对称与非对称量化算法

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，**线性量化（Linear Quantization）** 是把浮点模型转化为 INT8 / INT4 算子最核心的数学工具。线性量化的本质是建立一个从连续实数空间 $\mathbb{R}$ 到离散整数空间 $\mathbb{Z}$ 的线性映射。

今天我们将深入推导**对称量化 (Symmetric)** 与 **非对称量化 (Asymmetric)** 的数学公式，并分析它们在端侧硬件计算图中的底层开销。

---

## 1. 线性量化通用数学映射模型

线性量化假设连续实数 $r \in [r_{\text{min}}, r_{\text{max}}]$ 与整数 $q \in [q_{\text{min}}, q_{\text{max}}]$ 之间存在如下**仿射变换 (Affine Mapping)** 关系：

$$r = S \cdot (q - Z)$$

反向从实数 $r$ 到整数 $q$ 的量化公式为：

$$q = \text{clamp}\left( \text{round}\left( \frac{r}{S} \right) + Z, \, q_{\text{min}}, \, q_{\text{max}} \right)$$

其中截断函数定义为：

$$\text{clamp}(v, a, b) = \min(\max(v, a), b)$$

核心参数定义：
- **$S$ (Scale / 缩放因子)**：正实数，代表每个离散整数刻度所表示的真实实数跨度。
- **$Z$ (Zero-Point / 零点)**：整数，代表真实实数 $r=0$ 在量化整数空间中对应的编码值。
- **$q_{\text{min}}, q_{\text{max}}$**：整数取值边界（对于 INT8 为 $[-128, 127]$，对于 UINT8 为 $[0, 255]$）。

---

## 2. 对称量化 (Symmetric Quantization) 原理

对称量化的核心假设是：**实数零点 $r=0$ 严格映射到整数零点 $q=0$（即 $Z = 0$）**。

```
实数空间:  -[|r_max|] ----------- 0 ----------- +[|r_max|]
               |                 |                 |
整数空间:    -127 -------------- 0 -------------- +127
```

### 2.1 Scale 计算公式

为了保证零点对齐且不超界，实数最大绝对值 $\alpha = \max(|r_{\text{min}}|, |r_{\text{max}}|)$ 映射到整数界限 $q_{\text{max}}$（如 127）：

$$S = \frac{\max(|r_{\text{min}}|, |r_{\text{max}}|)}{q_{\text{max}}}$$

$$q = \text{clamp}\left( \text{round}\left( \frac{r}{S} \right), \, -q_{\text{max}}, \, q_{\text{max}} \right)$$

### 2.2 硬件计算优势

对称量化在端侧硬件（如 ARM NEON / GPU / NPU）中具有极高的计算效率。以两个矩阵乘法 $Y = X \cdot W$ 为例：

$$Y_{\text{real}} = (S_X \cdot X_{\text{int8}}) \cdot (S_W \cdot W_{\text{int8}}) = (S_X \cdot S_W) \cdot (X_{\text{int8}} \cdot W_{\text{int8}})$$

> [!TIP]
> **硬件极速特性**：
> 底层硬件只需用极其高效的 INT8 硬件乘法器计算 $X_{\text{int8}} \cdot W_{\text{int8}}$，最后在输出时**仅乘以一次标量** $(S_X \cdot S_W)$ 即可完成反量化。没有额外的减法偏置指令！

---

## 3. 非对称量化 (Asymmetric Quantization) 原理

对于经过非线性激活函数（如 ReLU、Sigmoid）后的张量，数据可能极度倾斜（例如分布在 $[0, 50]$ 之间，完全没有负数）。

如果使用对称量化，负数区间的 128 个整数桶将被完全浪费，导致有效量化分辨率降低一半！**非对称量化允许 $Z \neq 0$**，从而将离散整数区间全面覆盖实际数据范围。

```
实数空间:      r_min --------------------------- r_max
                 |                                 |
整数空间:    q_min(0) ------------------------- q_max(255)
                         Z (对应 r=0)
```

### 3.1 Scale 与 Zero-Point 计算公式

设整数范围为 $[q_{\text{min}}, q_{\text{max}}]$（通常使用 UINT8 $[0, 255]$）：

$$S = \frac{r_{\text{max}} - r_{\text{min}}}{q_{\text{max}} - q_{\text{min}}}$$

由 $r_{\text{min}} = S \cdot (q_{\text{min}} - Z)$ 可导出 Zero-Point 公式：

$$Z = \text{round}\left( q_{\text{min}} - \frac{r_{\text{min}}}{S} \right)$$

为了保证实际的 0 值在量化后也能被准确表达（避免 0 变成非零产生误差），$Z$ 必须进行四舍五入并截断到 $[q_{\text{min}}, q_{\text{max}}]$。

### 3.2 端侧计算开销展开

非对称量化虽然提高了利用率，但付出了硬件计算变慢的代价。我们来展开非对称矩阵乘法：

$$Y = X \cdot W = S_X (X_{\text{int8}} - Z_X) \cdot S_W (W_{\text{int8}} - Z_W)$$

$$Y = S_X S_W \left[ \underbrace{X_{\text{int8}} W_{\text{int8}}}_{\text{核心 INT8 乘法}} - \underbrace{Z_W \sum X_{\text{int8}}}_{\text{激活值规约项}} - \underbrace{Z_X \sum W_{\text{int8}}}_{\text{权重规约项(可预算)}} + \underbrace{N \cdot Z_X Z_W}_{\text{常数偏置}} \right]$$

> [!WARNING]
> **性能惩罚**：
> 出现了额外项 $Z_W \sum X_{\text{int8}}$！由于输入 $X_{\text{int8}}$ 随运行时动态变化，硬件必须在运行时对输入按行进行额外累加求和（Reduction Sum），增加了额外的 CPU/NPU 指令开销。

---

## 4. 实战演练：两种量化算法的代码对比

我们编写 Python 代码，对比对称量化与非对称量化在倾斜分布数据（如 $[ -2.0, 18.0 ]$）上的编码精度与重建误差。

```python
import numpy as np

def quantize_symmetric(r: np.ndarray, bit_width: int = 8):
    """ 对称量化 (INT8 [-127, 127]) """
    q_max = (1 << (bit_width - 1)) - 1 # 127 for 8-bit
    alpha = np.max(np.abs(r))
    scale = alpha / q_max if alpha != 0 else 1.0
    zero_point = 0
    
    q = np.clip(np.round(r / scale), -q_max, q_max).astype(np.int8)
    return q, scale, zero_point

def quantize_asymmetric(r: np.ndarray, bit_width: int = 8):
    """ 非对称量化 (UINT8 [0, 255]) """
    q_min = 0
    q_max = (1 << bit_width) - 1 # 255 for 8-bit
    
    r_min, r_max = np.min(r), np.max(r)
    if r_max == r_min:
        scale = 1.0
        zero_point = 0
    else:
        scale = (r_max - r_min) / (q_max - q_min)
        zero_point = int(np.round(q_min - r_min / scale))
        zero_point = np.clip(zero_point, q_min, q_max)
        
    q = np.clip(np.round(r / scale) + zero_point, q_min, q_max).astype(np.uint8)
    return q, scale, zero_point

def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """ 通用反量化公式 r = S * (q - Z) """
    return scale * (q.astype(np.float32) - zero_point)

if __name__ == "__main__":
    np.random.seed(42)
    # 模拟一个经过 ReLU 后倾斜的激活值分布 [-2.0, 18.0]
    data = np.random.normal(loc=5.0, scale=3.0, size=(1000,)).astype(np.float32)
    data = np.clip(data, -2.0, 18.0)
    
    # 1. 执行对称量化
    q_sym, s_sym, zp_sym = quantize_symmetric(data)
    r_sym = dequantize(q_sym, s_sym, zp_sym)
    mse_sym = np.mean((data - r_sym) ** 2)
    
    # 2. 执行非对称量化
    q_asym, s_asym, zp_asym = quantize_asymmetric(data)
    r_asym = dequantize(q_asym, s_asym, zp_asym)
    mse_asym = np.mean((data - r_asym) ** 2)
    
    print("=== 单层激活值倾斜数据量化精度对比 ===")
    print(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")
    print(f"1. 对称量化 (Symmetric)   | Scale: {s_sym:.6f} | ZP: {zp_sym:3d} | MSE 均方误差: {mse_sym:.6e}")
    print(f"2. 非对称量化(Asymmetric) | Scale: {s_asym:.6f} | ZP: {zp_asym:3d} | MSE 均方误差: {mse_asym:.6e}")
    print(f"\n[观察结论]: 非对称量化的 MSE 明显更小！因为全量 256 个桶被集中利用在偏置数据区间。")
```

---

## 5. 思考与课后练习

### 思考题 1：工业界推理引擎的选择策略
TensorRT、MNN、NCNN 等端侧引擎在处理权重 (Weight) 时几乎全部采用**对称量化**，而在处理激活值 (Activation) 时经常提供非对称量化选项。
* 请结合算子计算效率与特征图分布特点，解释这一工程决策的背后逻辑。

### 思考题 2：Scale 逼近 2 的幂次 (Shift Quantization)
在嵌入式单片机或低端 NPU 中，乘法器硬件可能非常昂贵。
* 思考：如果我们强制限制 $Scale = 2^{-k}$（即 Scale 是 2 的整数次幂），在 C++ 代码中如何用极高效的**位移指令 `>> k`** 替代浮点乘法？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 $r = S \cdot (q - Z)$ 公式及其推导，是对称与非对称量化的核心。在工程实践中，必须在“非对称的高表达精度”与“对称的极致计算速度”之间做明确的权衡（Trade-off）。
