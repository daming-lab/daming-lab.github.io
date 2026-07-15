# Day 11: MLP 层与 GELU 激活函数

## 今日目标
理解 Transformer 中的前馈神经网络 (FFN/MLP) 及其非线性变换。

## 详细任务

### 1. MLP 的结构 (30 min)
- **知识点**：通常由两层线性层组成，第一层升维（4x），第二层降维回原维度。
- **数学表示**：$\text{FFN}(x) = \text{max}(0, xW_1 + b_1)W_2 + b_2$。

### 2. GELU 激活函数 (45 min)
- **概念**：Gaussian Error Linear Unit，现代模型（如 BERT, Llama）的标准。
- **任务**：实现 `gelu(x)`，可以用 $0.5x(1 + \text{tanh}(\sqrt{2/\pi}(x + 0.044715x^3)))$ 的近似公式。

### 3. 实战练习 (60 min)
- **任务**：构建一个 `MLP` 类。
    - 输入维度: 512。
    - 中间扩展维度: 2048。
    - 输出维度: 512。
- **实验**：对比 `ReLU` 和 `GELU` 在处理负值输入时的输出平滑度。

## 推荐阅读
- [GELU Activation Function Paper](https://arxiv.org/abs/1606.08415)

---
> [!TIP]
> 记录下你的 `MLP` 实现，它是模型中计算量占比极大（通常约 2/3）的部分。
