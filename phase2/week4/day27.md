# Day 27: 量化感知训练 (QAT) 概念

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，当传统的训练后量化（PTQ - Post-Training Quantization）遇到低比特（如 INT4 / INT3）或对精度极度敏感的模型时，往往会出现精度大幅滑坡且无法恢复的现象。

为了破局，工业界引入了 **量化感知训练 (QAT - Quantization-Aware Training)**。今天我们将深入探讨 QAT 的核心思想：**伪量化 (Fake Quantization)** 机制与 **直通估计器 (STE - Straight-Through Estimator)**。

---

## 1. PTQ 与 QAT 的核心差异

```mermaid
graph TD
    subgraph PTQ["训练后量化 (PTQ - Post-Training Quantization)"]
        TrainFP32_1["1. 训练好的 FP32 模型"] --> Calib["2. 校准集计算 Scale/ZP"]
        Calib --> ExportINT8_1["3. 直接导出 INT8 模型 (可能精度滑坡)"]
    end

    subgraph QAT["量化感知训练 (QAT - Quantization-Aware Training)"]
        TrainFP32_2["1. 训练好的 FP32 模型"] --> AddFakeQuant["2. 插入伪量化节点 (Fake Quant)"]
        AddFakeQuant --> QAT_Train["3. 带量化噪声微调训练 (STE 梯度透传)"]
        QAT_Train --> ExportINT8_2["4. 导出高质量 INT8 模型 (精度无损)"]
    end
```

### 为什么 QAT 能够恢复精度？
PTQ 是“先训练完，强行干裁”。而 QAT 是在训练/微调阶段，在前向传播中**故意注入量化噪声与截断**。网络权重在梯度更新过程中，会自适应地调整自身数值分布，避开对量化敏感的区域，从而“学会”在量化噪声干扰下依然保持极高的准确率！

---

## 2. 伪量化 (Fake Quantization) 机制

在 QAT 训练时，模型在硬件层面依然是以 **FP32 单精度浮点** 进行运算的，但我们在关键权重量化与激活量化节点前插入了 **伪量化 (Fake Quantization) 算子**：

$$x_{\text{fake}} = \text{Dequantize}\left( \text{Quantize}(x) \right) = S \cdot \left( \text{clamp}\left( \text{round}\left( \frac{x}{S} \right) + Z, q_{\text{min}}, q_{\text{max}} \right) - Z \right)$$

```
数据流转 (FP32 -> FP32, 但数值已被离散化):
x (FP32: 3.14159) ---> Quantize ---> Integer (3) ---> Dequantize ---> x_fake (FP32: 3.00000)
```

- **前向传播 (Forward Pass)**：数据 $x$ 被强制映射为离散刻度值 $x_{\text{fake}}$（如 $3.14159 \to 3.0$）。接下来的矩阵乘法接收到的是带有阶跃噪声的 $x_{\text{fake}}$。
- **导出部署 (Export)**：训练结束后，剥离反量化步骤，将 $x_{\text{fake}}$ 恢复真正的二进制 INT8/INT4 权重导出。

---

## 3. 直通估计器 (Straight-Through Estimator, STE)

在 QAT 中，反向传播（Backpropagation）遇到了一个致命的数学阻碍：

**取整函数 $y = \text{round}(x)$ 的导数在绝大多数实数位置处处为 $0$！**

$$\frac{d}{dx} \text{round}(x) = 0 \quad (\text{for all } x \notin \mathbb{Z} + 0.5)$$

如果在反向传播中使用链式法则：

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial x_{\text{fake}}} \cdot \underbrace{\frac{\partial x_{\text{fake}}}{\partial x}}_{= 0} = 0$$

梯度流在伪量化节点处**彻底断裂（Gradient Vanishing）**，导致底层的神经网络 FP32 权重完全无法得到更新！

### STE (直通估计器) 求解技巧
为了打破这一尴尬局面，Yoshua Bengio 等人提出了 **STE (Straight-Through Estimator)**：

> **STE 假定**：在前向传播时使用完整的 `round(x)` 离散截断；但在反向传播计算梯度时，强行假设 `round(x)` 是一个恒等映射（Identity Function），其导数恒为 1！

$$\text{Backward Step: } \frac{\partial \text{round}(x)}{\partial x} \approx 1$$

$$\implies \frac{\partial L}{\partial x} \approx \frac{\partial L}{\partial x_{\text{fake}}}$$

梯度就像水流一样“直通”过取整节点，无阻碍地更新底层高精度 FP32 权重！

```
前向传播 (Forward):  x --------> [ round(x) 阶跃截断 ] --------> x_fake
                                     |
后向传播 (Backward): dL/dx <----- [ STE 恒等透传 d/dx=1 ] <----- dL/dx_fake
```

---

## 4. 实战演练：手写带 STE 的 PyTorch/NumPy 伪量化节点

我们用 Python 模拟 PyTorch 中自定义 Autograd 算子 `FakeQuantizeSTE` 的底层原理，验证伪量化干扰下的梯度透传。

```python
import numpy as np

class FakeQuantizeSTE:
    """
    模拟带 STE (Straight-Through Estimator) 的伪量化节点
    """
    def __init__(self, scale: float = 0.1, q_min: int = -128, q_max: int = 127):
        self.scale = scale
        self.q_min = q_min
        self.q_max = q_max

    def forward(self, x: np.ndarray) -> np.ndarray:
        """ 前向传播: 引入取整与截断噪声 """
        self.saved_x = x.copy()
        
        # 1. 模拟量化 (Quantize)
        q = np.clip(np.round(x / self.scale), self.q_min, self.q_max)
        # 2. 模拟反量化 (Dequantize) 变回 FP32 数值
        x_fake = q * self.scale
        return x_fake

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """ 反向传播: STE 直通估计器 (梯度原样透传) """
        # 对于落在 [q_min * scale, q_max * scale] 内的梯度原样透传
        # 超出截断区间的梯度置 0 (Clipping Gradient Mask)
        grad_input = grad_output.copy()
        mask = (self.saved_x >= self.q_min * self.scale) & (self.saved_x <= self.q_max * self.scale)
        grad_input[~mask] = 0.0
        return grad_input

if __name__ == "__main__":
    np.random.seed(42)
    fake_quant = FakeQuantizeSTE(scale=0.25)
    
    # 模拟输入权重参数 w (FP32)
    w = np.array([0.12, 0.58, 1.23, -0.87, 2.50], dtype=np.float32)
    print(f"原始 FP32 权重 w      : {w}")
    
    # 1. 前向传播
    w_fake = fake_quant.forward(w)
    print(f"伪量化后 w_fake (FP32): {w_fake}")
    
    # 假设上游损失函数传回的梯度 grad_loss
    grad_loss = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    
    # 2. STE 反向传播
    grad_w = fake_quant.backward(grad_loss)
    print(f"STE 反向传播透传梯度  : {grad_w}")
    
    # 3. 模拟梯度更新
    lr = 0.1
    w_updated = w - lr * grad_w
    print(f"梯度更新后的 FP32 权重 : {w_updated}")
    
    print("\n[验证结论]: 在前向伪量化噪声干预下，凭借 STE 梯度原样透传，高精度权重成功完成了优化更新！")
```

---

## 5. 思考与课后练习

### 思考题 1：QAT 中的可学习量化参数 (LSQ - Learned Step Size Quantization)
在传统 QAT 中，Scale $S$ 是固定不变的。但在 LSQ 算法中，把 Scale $S$ 设为一个可训练参数（Leaf Variable）。
* 请推导：如何利用链式法则计算损失函数对 Scale 的梯度 $\frac{\partial L}{\partial S}$？这将允许 Optimizer 自动学习出最合理的 $S$。

### 思考题 2：工业部署落地考量
为什么在实际的端侧 AI 项目落地中（如车载检测、手机相册分类），工程师大多优先使用 PTQ，只有在 PTQ 精度严重滑坡时才使用 QAT？（提示：从训练成本、数据依赖与重新训练周期考虑）。

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **伪量化 (Fake Quantization)** 与 **直通估计器 (STE)**，是理解 QAT 与先进量化算法（如 LSQ、DoReFa-Net）的核心。它打破了离散阶跃不可导的僵局，让神经网络能够在量化噪声中学会自我进化。
