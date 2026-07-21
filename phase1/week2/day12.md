# Day 12: 位置编码 (Positional Encoding) 原理

注意力机制（Self-Attention）有一个先天缺陷：它是**无序的（Permutation Invariance）**。如果不做任何处理，把一句话中的词打乱，模型算出来的 Attention Map 和输出表征除了词对应的位置发生交换外，内容完全相同。为了让 Transformer 能够识别词的语序（如分辨“我吃苹果”与“苹果吃我”），我们必须引入位置编码。

---

## 1. 为什么需要位置编码？

### 1.1 并行化带来的代价
在 RNN 中，语序是通过隐状态 $h_t$ 随时间步的递归流动自然蕴含的。但 Transformer 舍弃了循环结构以实现全局并行，导致注意力矩阵在计算 $Q K^T$ 时只做点积，对序列中的顺序毫无感知。

### 1.2 为什么不能直接加位置序号 $[1, 2, 3 \dots]$？
如果直接把位置的绝对索引（如第一个词加 1，第 1000 个词加 1000）作为特征加到 Embedding 向量中：
1. **数值淹没**：当句子很长时，位置值会变得极大，而 Embedding 激活值一般都在 $[-1.0, 1.0]$ 附近。位置值会彻底淹没词本身的语义特征。
2. **泛化性极差**：如果训练时模型最长只见过 512 长度的文本，那么在推理时遇到长度 1024 的句子，模型将不知道该如何处理从 513 到 1024 这段从未见过的数值区间。

---

## 2. 经典正余弦位置编码 (Sinusoidal PE)

在 Transformer 奠基论文中，作者提出了一种精妙的使用三角函数生成位置编码的方法。对于位置为 $pos$、特征维度索引为 $i$ 的位置编码元素：

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)$$

其中：
- $pos$ 是 Token 在序列中的位置索引（如 0, 1, 2, ...）。
- $i$ 是通道维度的索引（从 0 到 $d_{model}/2 - 1$）。
- $10000$ 是人为设定的波长基底。

```
特征维度 (Dimension) ──►
位置 pos
  │   [ sin(w0), cos(w0), sin(w1), cos(w1), ... ]  ◄── 频率随维度指数递减
  ▼   [ sin(2w0), cos(2w0), sin(2w1), cos(2w1), ... ]
      [ sin(3w0), cos(3w0), sin(3w1), cos(3w1), ... ]
```

### 设计的妙处：
1. **数值范围受限**：三角函数的值域天然在 $[-1.0, 1.0]$ 内，不会产生数值越界，能与规范化后的词嵌入完美相加。
2. **相对位置线性可表**：由于三角函数的和差化积公式，对于任意固定的偏移量 $k$，位置 $pos + k$ 的编码 $PE_{pos+k}$ 可以由 $PE_{pos}$ 通过一个只与 $k$ 有关的线性投影矩阵表示。这让模型极易学习到相对距离关系。

---

## 3. 旋转位置编码 RoPE (Rotary Position Embedding)

经典正余弦编码是**绝对位置编码**（直接与词嵌入相加）。但在自回归生成大模型（如 Llama、Qwen、Gemma）中，主流方案已经几乎全部转向了 **RoPE**（旋转位置编码）。

### 3.1 RoPE 的核心思想：复数平面旋转
RoPE 并不把位置向量“加”到词嵌入上，而是通过**旋转**来注入位置信息。
将 $d_{model}$ 维特征向量两两分组，视作 $d_{model}/2$ 个二维复数平面。
对于位置 $pos$ 处的 Query 向量中的某个二维子向量 $q = [q_1, q_2]^T$，我们将其旋转一个正比于位置的旋转角 $\theta_i$：

$$\tilde{q} = \begin{pmatrix} \cos(pos \cdot \theta_i) & -\sin(pos \cdot \theta_i) \\ \sin(pos \cdot \theta_i) & \cos(pos \cdot \theta_i) \end{pmatrix} \begin{pmatrix} q_1 \\ q_2 \end{pmatrix}$$

其中频率 $\theta_i = 10000^{-2(i-1)/d}$。

### 3.2 为什么旋转能表达相对位置？
当计算位置 $pos_q$ 的 Query 与位置 $pos_k$ 的 Key 的内积时（即算注意力得分）：

$$\langle \mathbf{R}_{pos_q} q, \mathbf{R}_{pos_k} k \rangle = q^T \mathbf{R}_{pos_k - pos_q} k$$

在旋转矩阵的作用下，**两个位置的内积结果最终只与它们的相对距离 $pos_k - pos_q$ 相关**。这不仅保留了绝对位置信息，还以数学上极优雅的方式实现了相对位置编码。

---

## 4. 端侧 AI 部署特殊考量：RoPE 的 In-place 计算优化

在端侧 C++/CUDA 引擎（如 llama.cpp、MNN）中，位置编码的计算效率关乎注意力算子的整体表现。

### 4.1 避免显式构建大矩阵
在手写 Python 代码时，我们倾向于生成一个巨大的旋转矩阵做矩阵相乘。但在端侧，这是不可接受的显存与计算浪费。
**优化方案：In-place（就地）变换**。
我们直接在 Query 和 Key 的数据指针上循环处理，对于每一对相邻元素 $x_{2i}$ 和 $x_{2i+1}$：
```cpp
// 伪代码：在线就地旋转计算，无需任何临时 Tensor 空间
float cos_val = cos(pos * theta);
float sin_val = sin(pos * theta);
float tmp1 = q[2*i];
float tmp2 = q[2*i + 1];
q[2*i]     = tmp1 * cos_val - tmp2 * sin_val;
q[2*i + 1] = tmp1 * sin_val + tmp2 * cos_val;
```
这一步通常被高度融合成一个融合算子，并利用 **NEON（ARM 架构向量加速）** 或 **AVX（Intel 架构）** 的 SIMD（单指令多数据）并行指令在一条时钟周期内完成多组通道的旋转计算。

### 4.2 长文本外推（RoPE Scaling）
当端侧需要处理超出预训练长度（如 4K）的长文本（如 32K）时，直接外推会导致三角函数角度过大而失效。
端侧部署常用 **RoPE 线性内插（Linear Interpolation）** 或 **YaRN** 缩放技术：通过改变基底 $\theta$ 的波长（相当于将旋转频率按比例调慢），使长文本的角度分布重新映射到训练过的区间内，从而无需微调即可支持超长文本。

---

## 5. 实战练习：生成正余弦位置编码

我们手写实现标准的正余弦位置编码生成函数，并观察其分布。

### 5.1 代码实现

```python
import numpy as np

def get_sinusoidal_pe(seq_len, d_model):
    pe = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(d_model // 2):
            # 计算频率分母
            denom = np.power(10000, (2 * i) / d_model)
            # 偶数通道应用 sin，奇数通道应用 cos
            pe[pos, 2 * i] = np.sin(pos / denom)
            pe[pos, 2 * i + 1] = np.cos(pos / denom)
    return pe

# --- 测试与参数 ---
seq_len = 100
d_model = 512

pe_matrix = get_sinusoidal_pe(seq_len, d_model)
print("位置编码矩阵 Shape:", pe_matrix.shape)
print("第 1 个 Token 的前 6 维:", np.round(pe_matrix[0, :6], 4))
print("第 2 个 Token 的前 6 维:", np.round(pe_matrix[1, :6], 4))
```

### 5.2 验证周期性波形
生成的 `pe_matrix` 每一行是一个词的位置编码。如果你去绘制它：
- 水平轴是特征通道维（0 到 512），垂直轴是序列位置（0 到 100）。
- 靠近左边的维度频率非常高（波形密集），越往右边频率越慢，波形越稀疏。这种设计保证了低维捕捉近距离特征，高维提供长周期跨度的粗略位置信息。

---

## 6. 思考与课后练习

### 思考题 1：为什么 RoPE 适合 KV Cache 的动态更新？
在自回归生成中，我们每步只生成一个新 Token。
* 使用**绝对位置编码**（如 Bert），如果序列发生改变，之前所有的编码是否要重新计算？
* 使用 **RoPE**，新生成的 Token 位置是已知且固定的。我们是否只需要对新 Token 算一次就地旋转，而不需要动已存入 KV Cache 的历史 Token 数据？

### 思考题 2：如何用 NumPy 广播（Broadcast）特性写一个无循环的极速 PE 生成器？
* 练习编写一个无嵌套循环的 `get_sinusoidal_pe_fast(seq_len, d_model)`。
  *(提示：通过创建 `pos = np.arange(seq_len)[:, np.newaxis]` 和 `div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))`，直接用矩阵乘法和正余弦函数一次性生成结果。)*

---

> [!IMPORTANT]
> 理解相对位置和绝对位置的关系是现代大模型架构的基础。尤其是 **RoPE 的就地旋转（In-place Rotary）**，是任何端侧推理引擎（如 llama.cpp）中最为频繁执行的加速优化点之一。
