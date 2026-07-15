# Day 23: 对称与非对称量化算法

## 今日目标
掌握最通用的线性量化数学公式。

## 详细任务

### 1. 对称量化 (Symmetric) (45 min)
- **特点**：Zero-Point 固定为 0，只计算 Scale。映射公式：$q = \text{round}(x / S)$。
- **优点**：计算效率极高。

### 2. 非对称量化 (Asymmetric) (60 min)
- **特点**：映射公式：$q = \text{round}(x / S) + Z$。
- **任务**：手演推导 $S = (\max - \min) / (2^b - 1)$ 的计算过程。

### 3. 实战练习 (60 min)
- **任务**：实现 `quantize_linear(x, bit_width=8, symmetric=True)`。
    - 处理 Outliers：使用 `np.clip` 确保结果不越界。
    - 实现对应的 `dequantize` 反量化函数。
- **实验**：针对一个带负偏移的分布（如 -10 到 50），对比对称和非对称量化的重建误差。

## 推荐阅读
- [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630)

---
> [!IMPORTANT]
> 理解 $Z$ (Zero-Point) 的作用。它是将非平衡分布（例如 ReLU 后的全正数分布）对齐到整数零点的核心手段。
