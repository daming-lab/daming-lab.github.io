# Day 8: Softmax 与数值稳定性

在端侧 AI 部署（如手机、边缘计算盒子）中，数值稳定性是决定模型能否正常运行的关键因素。本文将带你从数学公式出发，深入探究 `Softmax` 算子在计算机浮点系统中的溢出风险，并掌握在底层开发（如 C++、NEON 汇编、量化算子）中不可或缺的**数值稳定优化技巧**。

---

## 1. Softmax 的数学背景与定义

`Softmax` 是多分类问题及 Transformer 注意力机制（Attention Map）的核心算子。它的数学表达式为：

$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{N} e^{x_j}}$$

### 核心物理特性：
1. **概率映射**：将任意实数向量 $x \in \mathbb{R}^N$ 映射为概率分布 $p \in (0, 1)^N$，且满足 $\sum_{i=1}^N p_i = 1$。
2. **单调性**：若 $x_i > x_j$，则 $\text{Softmax}(x_i) > \text{Softmax}(x_j)$，保持元素间的相对大小顺序。
3. **拉大差距（“Soft-Max”）**：指数函数 $e^x$ 的增长极快，这使得输入向量中微小的差异在输出概率中会被显著放大，从而突出最大值。

---

## 2. 数值不稳定性的根源：为什么直接 $\exp(x)$ 必崩？

在纸面上写公式时，我们假设实数具有无限的精度和范围。但在计算机中，浮点数是用有限的位数（Bits）表示的。

### 2.1 浮点数格式与指数极限

不同的数值格式在硬件中的取值范围存在严格上限：

| 格式 | 符号位 (Sign) | 指数位 (Exponent) | 尾数位 (Fraction) | 最大可表示值 (Max Value) | $e^x$ 不溢出的最大输入 $x_{max}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32** (单精度) | 1 bit | 8 bits | 23 bits | $\approx 3.40 \times 10^{38}$ | **$\approx 88.72$** |
| **FP16** (半精度) | 1 bit | 5 bits | 10 bits | **$65504$** | **$\approx 11.09$** |
| **BF16** (Brain) | 1 bit | 8 bits | 7 bits | $\approx 3.39 \times 10^{38}$ | **$\approx 88.72$** |

> [!WARNING]
> 在端侧推理（通常采用 FP16 混合精度）中，只要输入向量中任意元素 $x_i \ge 12$，直接计算 $e^{12} \approx 162754 > 65504$ 就会发生 **上溢 (Overflow)**，在硬件中直接变成 `inf`！

### 2.2 两大灾难场景分析

#### 场景一：上溢 (Overflow)
若输入向量为 $x = [10, 20, 1000]$：
1. 计算分子 $e^{1000} \to \text{inf}$。
2. 分母求和也会累加到 $\text{inf}$。
3. 最终计算：
   - 对于 $x_1$: $\frac{e^{10}}{\text{inf}} \to 0$
   - 对于 $x_2$: $\frac{e^{20}}{\text{inf}} \to 0$
   - 对于 $x_3$: $\frac{\text{inf}}{\text{inf}} \to \text{nan}$ (NaN: Not a Number)
   
模型输出一旦出现 `NaN`，就会像毒瘤一样通过反向传播（训练期）或后续算子（推理期）污染整个网络，导致输出彻底失效。

#### 场景二：下溢 (Underflow) 与除零错误
若输入向量全为极小的负数，例如 $x = [-1000, -1000, -1000]$：
1. 所有的指数分子 $e^{-1000} \to 0$。
2. 分母求和 $\sum e^{x_j} \to 0$。
3. 最终计算 $\frac{0}{0} \to \text{nan}$。即使分子未完全下溢为 0，当分母小到超出浮点表示精度而归零时，也会引发 **除以零 (Division by Zero)** 异常。

---

## 3. 数值稳定优化：减去最大值 (Safe Softmax)

为了消除溢出风险，工业界和学术界通用一个数学技巧：**平移不变性 (Translation Invariance)**。

### 3.1 数学等价性证明

对输入向量中的每个元素减去一个常数 $C$，Softmax 的输出结果保持不变：

$$\text{Softmax}(x_i - C) = \frac{e^{x_i - C}}{\sum_{j=1}^{N} e^{x_j - C}} = \frac{e^{x_i} \cdot e^{-C}}{\sum_{j=1}^{N} \left( e^{x_j} \cdot e^{-C} \right)} = \frac{e^{-C} \cdot e^{x_i}}{e^{-C} \cdot \sum_{j=1}^{N} e^{x_j}} = \frac{e^{x_i}}{\sum_{j=1}^{N} e^{x_j}} = \text{Softmax}(x_i)$$

### 3.2 为什么选择 $C = \max(x)$？

如果我们令 $C = x_{\text{max}} = \max(x_1, x_2, \dots, x_N)$，则变换后的输入向量 $\tilde{x}_i = x_i - x_{\text{max}}$ 具备以下完美特性：

1. **绝对防上溢**：因为 $x_i \le x_{\text{max}}$，所以所有 $\tilde{x}_i \le 0$。
   - 指数运算结果 $e^{\tilde{x}_i} \in (0, 1]$。最大项必定为 $e^0 = 1$。
   - 所有的中间分子最大仅为 $1$，绝对不会超过硬件表示上限，彻底杜绝了**上溢**。
2. **绝对防除零下溢**：
   - 因为最大项 $\tilde{x}_{\text{max}} = 0$，其指数 $e^0 = 1$。
   - 分母（所有指数项之和）满足：
     $$\sum_{j=1}^{N} e^{\tilde{x}_j} \ge e^{\tilde{x}_{\text{max}}} = 1$$
   - 分母永远大于等于 $1$，即使其他所有项全部下溢归零，分母也绝不会为 0，彻底杜绝了**除零错误**。

---

## 4. 端侧 AI 部署特殊考量

在边缘设备（如手机、IoT 芯片、车规级 NPU）中，计算资源和带宽极度受限。

### 4.1 FP16 的双刃剑
端侧推理引擎（如 MNN、NCNN、TFLite）普遍支持 FP16 浮点格式以实现 2 倍的访存带宽缩减和算力翻倍。但在 FP16 下，$x > 11$ 就会导致 $e^x$ 溢出。因此，**在写端侧 C++ 推理算子时，必须在取 $\exp$ 之前寻找并减去最大值**。

### 4.2 INT8 量化下的 Softmax
在纯定点数（INT8）推理中，指数函数 $e^x$ 和除法是非常昂贵的操作（通常硬件没有直接的指令支持，或者执行周期长）。
端侧推理引擎常见的替代方案：
1. **查表法 (Look-Up Table, LUT)**：预先将 $[-e_{\text{range}}, 0]$ 区间的指数函数值计算并缩放到固定的定点数格式，保存在内存表中。运行时通过索引直接读取。
2. **多项式逼近 / Taylor 展开**：在受限区间内，使用二次或三次多项式逼近 $e^x$ 的值。
3. **移位逼近 (Shift-based)**：利用 $2^x$ 代替 $e^x$，将底数转换成 2，从而将乘除法转换成高效率的位移操作（Bit-shift）。

---

## 5. 实战演练与代码验证

我们通过 Python 实验直观观察原生实现与数值稳定版实现的差异。

### 5.1 实验步骤

请打开同目录下的代码文件：[day8.py](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/phase1/week2/day8.py)。

1. **观察 `softmax` 原生实现**：
   ```python
   def softmax(n_list: list) -> list:
       total = sum(math.exp(x) for x in n_list)
       return [math.exp(i) / total for i in n_list]
   ```
2. **观察 `softmax_stable` 数值稳定版**：
   ```python
   def softmax_stable(n_list: list) -> list:
       max_val = max(n_list)
       total = sum(math.exp(x - max_val) for x in n_list)
       return [math.exp(i - max_val) / total for i in n_list]
   ```

### 5.2 验证不同数据集的输出

使用 Python 终端（或直接修改 `day8.py` 并运行）对以下边界情况进行测试：

#### 测试一：普通输入
```python
test_normal = [1.0, 2.0, 3.0]
# 预期：两版均正常输出概率，且与 SciPy 一致。
# [0.09003057, 0.24472847, 0.66524096]
```

#### 测试二：大值输入（模拟上溢）
```python
test_overflow = [1000.0, 999.0, 998.0]
# 1. 尝试使用基础版 softmax(test_overflow)：
#    结果会抛出 OverflowError: math range error (或返回 [nan, nan, nan])
# 2. 尝试使用稳定版 softmax_stable(test_overflow)：
#    减去最大值 1000 变为 [0, -1, -2]
#    计算 exp 得到 [1.0, 0.367879, 0.135335]，求和并归一化。
#    预期输出：[0.66524096, 0.24472847, 0.09003057] (没有发生溢出且正确计算了相对概率！)
```

#### 测试三：小值输入（模拟下溢）
```python
test_underflow = [-1000.0, -999.0, -998.0]
# 1. 尝试使用基础版 softmax(test_underflow)：
#    全部 exp 变为 0，分母为 0，抛出 ZeroDivisionError
# 2. 尝试使用稳定版 softmax_stable(test_underflow)：
#    减去最大值 -998 变为 [-2, -1, 0]
#    预期输出：[0.09003057, 0.24472847, 0.66524096]
```

---

## 6. 思考与课后练习

### 思考题 1：为什么在训练中常用 Log-Softmax？如何稳定地计算它？
在计算交叉熵损失（Cross-Entropy Loss）时，通常需要计算 $\log(\text{Softmax}(x))$。
如果先算 $\text{Softmax}$ 得到概率 $p$，再计算 $\log(p)$，会存在双重精度损失。
* **Log-Sum-Exp 技巧**：
  $$\log(\text{Softmax}(x_i)) = \log\left(\frac{e^{x_i}}{\sum e^{x_j}}\right) = x_i - \log\sum_{j=1}^{N} e^{x_j}$$
  请推导：为了防止 $\sum e^{x_j}$ 发生溢出，如何使用相似的平移不变性对这一步进行稳定化？
  *(提示：减去最大值 $m = \max(x)$，将公式改写为 $x_i - m - \log\sum e^{x_j - m}$)*

### 思考题 2：如何用 NumPy 实现一个支持多维 Tensor (Batch) 的稳定 Softmax？
在深度学习中，Softmax 通常作用在特定的轴上（例如 Shape 为 `[BatchSize, SeqLen, DictSize]` 的张量的最后一个维度）。
* 练习编写一个 Python 函数 `softmax_stable_nd(x, axis=-1)`。
* **注意点**：当使用 `np.max(x, axis=axis)` 后，需要使用 `keepdims=True` 来保持维度，以便在计算 `x - max_val` 时能够正确利用 NumPy 的广播机制（Broadcasting）。

---

> [!TIP]
> **本节小结**：
> 作为端侧 AI 工程师，必须建立对“数值范围和精度限制”的敬畏心。无论是优化 Softmax、LayerNorm 还是写激活函数（GELU/SILU），时刻注意浮点极限，是保证模型端侧部署后不出现 NaN 的第一道防线。
