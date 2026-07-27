# Day 11: MLP 层与 GELU 激活函数

在 Transformer Block 中，多头注意力机制（MHA）负责让 Token 之间进行信息交互（时间轴上的横向交互）；而**前馈神经网络（FFN/MLP）**则负责在每个 Token 内部进行非线性特征提取与维度投影（通道轴上的纵向变换）。今天我们将探讨 MLP 的结构、主导现代大模型的 `GELU` 激活函数，以及在端侧如何进行数学近似与硬件优化。

---

## 1. MLP/FFN 的结构与特征

标准的 Transformer 模块中，MHA 后紧跟着一个前馈神经网络层（Feed-Forward Network, FFN，也常被称为 MLP 层）。

### 1.1 经典双层 MLP 结构

经典结构包含两层线性全连接层，并在中间施加非线性激活函数：

$$\text{FFN}(x) = \text{Activation}(x W_1 + b_1) W_2 + b_2$$

```
输入 x: [1, d_model]  (例如 4096 维)
   │
   ▼
[1] 升维投影 (Up-Projection): x @ W1 + b1 ───► 维度膨胀: [1, d_ff] (例如 16384 维, W1 尺寸: [d_model, d_ff])
   │
   ▼
[2] 非线性激活 (Activation): GELU/ReLU     ───► 维度不变: [1, d_ff] (高维特征解耦与选择性激活)
   │
   ▼
[3] 降维投影 (Down-Projection): h @ W2 + b2 ───► 维度压缩: [1, d_model] (W2 尺寸: [d_ff, d_model])
   │
   ▼
输出 y: [1, d_model] ───► 与残差输入 x [1, d_model] 进行逐元素相加 (Element-wise Add)
```

#### 1. 深度设计哲学：“升维 $\to$ 激活 $\to$ 降维”

* **升维投影 (Up-Projection, $d_{model} \to 4 \times d_{model}$)**：
  在原始低维空间（如 4096 维）中，多头注意力提取到的复杂语义特征往往缠绕在一起，难以被简单的线性切分。通过第一层投影将特征拉伸至 4 倍高度的稀疏空间（如 16384 维），可以将不同含义的特征解耦并散开（**高维特征解耦**，详见专题推导：[Cover 定理与高维特征解耦](../../theory/cover_theorem.md)）。
* **非线性激活 (Non-linear Activation)**：
  在高维空间中通过 GELU 或 Swish 做“选择性打分与过滤”，抑制无用噪声，强化高价值的语义组合特征（类似于高维隐式记忆库查表）。
* **降维投影 (Down-Projection, $4 \times d_{model} \to d_{model}$)**：
  将高维空间过滤后的稀疏特征重新融合提炼，压缩回原始的 $d_{model}$ 维度，以保证输出张量与输入张量 shape 完全对齐，满足残差连接 $y = x + \text{FFN}(x)$ 的加法要求。

#### 2. 参数量占比 2/3 的数学推导

以隐藏层维度 $d_{model}$，FFN 扩展维度 $d_{ff} = 4 d_{model}$ 为例：
* 第一层矩阵 $W_1$ 参数量：$d_{model} \times d_{ff} = d_{model} \times (4 d_{model}) = 4 d_{model}^2$
* 第二层矩阵 $W_2$ 参数量：$d_{ff} \times d_{model} = (4 d_{model}) \times d_{model} = 4 d_{model}^2$
* **MLP 总参数量** $\approx 4 d_{model}^2 + 4 d_{model}^2 = \mathbf{8 d_{model}^2}$

作为对比，MHA（多头注意力机制）包含 $W_Q, W_K, W_V, W_O$ 四个矩阵，每个矩阵尺寸均为 $d_{model} \times d_{model}$：
* **MHA 总参数量** $\approx 4 \times (d_{model} \times d_{model}) = \mathbf{4 d_{model}^2}$

单层 Transformer Block 的主干参数占比为：
$$\frac{\text{MLP 参数}}{\text{MHA 参数} + \text{MLP 参数}} = \frac{8 d_{model}^2}{4 d_{model}^2 + 8 d_{model}^2} = \frac{8}{12} = \mathbf{\frac{2}{3} \ (66.7\%)}$$

> [!TIP]
> **端侧部署启示**：由于 MLP 占据了模型整块参数量的 2/3，在移动端（如手机、车机 NPU）推理自回归 Decode 阶段时，MLP 是造成内存带宽（Memory Bandwidth）瓶颈和显存占用的最大重灾区，也是端侧 INT4/INT8 量化与权重量化压缩（如 AWQ/GPTQ）的最核心优化对象。

### 1.2 现代大模型变体：SwiGLU

在 Llama 3、Gemma 等现代模型中，经典的 FFN 被更加强大的门控线性单元变体 **SwiGLU** 替代：

$$\text{SwiGLU}(x) = \left( \text{Swish}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right) W_{\text{down}}$$

它通过一个额外的门控矩阵 $W_{\text{gate}}$ 和逐元素相乘（哈达玛积 $\odot$）来控制特征流动。为了保持参数量与经典 FFN 大致对等，SwiGLU 的隐藏层维度 $d_{ff}$ 通常设置为约 $\frac{8}{3} d_{model}$，而非 $4 \times d_{model}$。

---

## 2. GELU 激活函数的数学与物理原理

传统的神经网络多采用 **ReLU**（$f(x) = \max(0, x)$），但现代模型（从 BERT, GPT-2 到后来的各类大模型）几乎全盘转向了 **GELU** (Gaussian Error Linear Unit)。

### 2.1 数学定义

GELU 将**随机正则化（Dropout）**的思想融入到了激活函数中。其定义为：

$$\text{GELU}(x) = x \cdot \Phi(x)$$

其中 $\Phi(x) = P(X \le x), X \sim \mathcal{N}(0, 1)$ 是标准正态分布的累积分布函数（CDF）：

$$\Phi(x) = \frac{1}{2} \left[ 1 + \text{erf}\left( \frac{x}{\sqrt{2}} \right) \right]$$

### 2.2 物理特性的优越性

```
  激活值 f(x)
      ▲
      │        /  GELU (平滑，有轻微下凹负值区)
      │       /
      │      / 
──────┼─────/────────► 输入 x
     /│    /
   _/ │   /   ◄── ReLU 在负数区完全为 0 (硬截断)
      │
```

1. **没有“硬截断”**：ReLU 在 $x < 0$ 时导数恒为 0，这会导致部分神经元一旦处于负值区就再也无法更新，造成“神经元坏死（Dying ReLU）”。
2. **平滑的负梯度**：GELU 在负值区保留了一个浅浅的下凹弧度（在 $x \approx -0.75$ 处取得极小值 $\approx -0.17$）。这种平滑的非零梯度允许微弱的信息在负值区间继续传播，实验证明能显著加快模型收敛速度并提高最终准确度。

---

## 3. 端侧 AI 部署特殊考量：超越函数近似与查表法

对于边缘设备（手机 CPU/GPU、DSP 或各类低功耗 NPU），直接计算高精度的误差函数 $\text{erf}(x)$ 或指数函数 $e^x$ 极其消耗时钟周期（这些超越函数在硬件底层通常需要十几次多项式迭代）。

为了提高端侧计算帧率，通常采用以下优化手段：

### 3.1 经典数学近似（Tanh 近似）

在主流浮点推理引擎中，常使用如下高精度的 Tanh 近似公式来替代标准的 GELU 计算：

$$\text{GELU}(x) \approx 0.5x \left( 1 + \tanh\left( \sqrt{\frac{2}{\pi}} \left( x + 0.044715x^3 \right) \right) \right)$$

这只需要一次 $\tanh$ 计算，极大地降低了运算复杂度。

### 3.2 极速近似（Fast GELU / Sigmoid 近似）

如果在极致追求性能的端侧场景，或者硬件不支持高效的 $\tanh$ 指令，可以使用 **Fast GELU**，其公式基于 Sigmoid：

$$\text{GELU}(x) \approx x \cdot \text{sigmoid}(1.702 x) = \frac{x}{1 + e^{-1.702 x}}$$

在编写 ARM NEON 汇编或使用 DSP 向量指令时，这可以通过快速乘法与移位来实现，计算开销极其低廉。

### 3.3 定点数 NPU 下的查表法 (LUT)

在纯整数（INT8/INT16）量化推理中，NPU 无法直接计算非线性的 $\tanh$ 或 $\text{sigmoid}$。
- **解决方案**：**查找表（Look-Up Table, LUT）**。
- 将输入范围（如 $[-6.0, 6.0]$）等分为 256 或 512 个小区间。
- 预先计算好每个区间边界点的 GELU 输出值，并缩放存储在一个 8 位或 16 位数组中（LUT 硬件寄存器）。
- 运行时，硬件通过输入的定点数值作为索引直接查表，对于非边界点采用**线性插值（Linear Interpolation）**计算。这种方式可以把复杂的激活函数时间复杂度降到常数 $O(1)$。

---

## 4. 实战练习：手写 MLP 模块并对比激活函数

我们使用 NumPy 手写一个包含激活函数的 `MLP` 层，并画出 ReLU 与 GELU 的数值曲线差异。

### 4.1 代码实现

新建或运行包含以下逻辑的 Python 测试程序：

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def gelu_approx(x):
    # 经典的 Tanh 近似公式实现
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def gelu_fast(x):
    # Fast GELU (Sigmoid 近似)
    return x * (1.0 / (1.0 + np.exp(-1.702 * x)))

class MLP:
    def __init__(self, in_dim, hidden_dim, out_dim, activation='gelu'):
        # 随机初始化权重
        self.W1 = np.random.randn(in_dim, hidden_dim) * 0.01
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, out_dim) * 0.01
        self.b2 = np.zeros(out_dim)
        
        if activation == 'relu':
            self.act = relu
        elif activation == 'gelu_fast':
            self.act = gelu_fast
        else:
            self.act = gelu_approx
            
    def forward(self, x):
        h = self.act(np.dot(x, self.W1) + self.b1)
        out = np.dot(h, self.W2) + self.b2
        return out

# --- 验证激活函数输出数值曲线 ---
test_x = np.linspace(-3.0, 3.0, 10)
print("输入值 x:")
print(f"  {np.round(test_x, 2)}")
print("ReLU(x) 值:")
print(f"  {np.round(relu(test_x), 2)}")
print("GELU 近似值 (Tanh):")
print(f"  {np.round(gelu_approx(test_x), 2)}")
print("GELU 极速值 (Sigmoid):")
print(f"  {np.round(gelu_fast(test_x), 2)}")
```

---

## 5. 思考与课后练习

### 思考题 1：SwiGLU 为什么更强大？隐藏维度如何折中？
SwiGLU（Swish Gated Linear Unit）比经典 MLP 引入了多一个权重矩阵，这势必带来更多的显存加载和参数体积。
* 为了使整个 Block 的参数量与经典 MLP（中间维度为 $4 \cdot d_{model}$）保持完全一致，SwiGLU 的中间隐藏维度 $d_{ff}$ 应该调整为多少？
  *(算账思路：经典 MLP 参数为 $2 \times d_{model} \times d_{ff}$；SwiGLU 含有三个矩阵，参数为 $3 \times d_{model} \times d_{ff\_swish}$。若二者相等，则 $d_{ff\_swish} = \frac{2}{3} d_{ff}$。若经典 $d_{ff} = 4 d_{model}$，则 SwiGLU 的 $d_{ff\_swish} = \frac{8}{3} d_{model}$)*

### 思考题 2：查表法 (LUT) 的精度瓶颈
在定点化量化（INT8）中，如果将浮点区间 $[-8.0, 8.0]$ 映射到 256 格的查表表中。
* 当输入为 $-10.0$ 或 $+12.0$（超出查表范围）时，端侧算子应该如何处理以防止溢出或数值截断？

---

> [!TIP]
> **本节小结**：
> MLP 在 Transformer 中扮演着“非线性知识库”的角色。在硬件层进行优化时，理解激活函数的不同近似计算公式，是利用向量加速指令（如 ARM NEON）编写高效定制算子的基础。
