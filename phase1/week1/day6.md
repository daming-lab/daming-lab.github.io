# Day 6: 高维张量与模型权重模拟

在 **AI Edge 知识图谱** 的 **同化与感性图式** 中，深度学习网络（如 ResNet, YOLOv8, Transformer）本质上是不同 Shape 的高维张量在层与层之间流转。

今天我们将探究 **全连接层 (Linear Layer)** 与 **2D 卷积层 (Conv2D Layer)** 权重的物理 Shape 含义，对比 **NCHW 与 NHWC 内存布局**，并用纯 NumPy 实现层级前向传播模拟。

---

## 1. 真实神经网络层的 Shape 物理含义

神经网络中每一个层（Layer）的权重和输入/输出张量都有严格的维度契约：

```mermaid
graph LR
    subgraph LinearLayer["全连接层 (Linear Layer)"]
        InputX["输入 X: [Batch, InFeatures]"] --> GEMM["Y = X · W^T + b"]
        WeightW["权重 W: [OutFeatures, InFeatures]"] --> GEMM
        BiasB["偏置 b: [OutFeatures]"] --> GEMM
        GEMM --> OutputY["输出 Y: [Batch, OutFeatures]"]
    end
```

### 1.1 2D 卷积层 (Conv2D) 的 4D 权重张量

在经典的 **NCHW** 布局中：
- **输入特征图 $X$**：$\text{Shape} = [B, C_{\text{in}}, H_{\text{in}}, W_{\text{in}}]$
- **卷积核权重 $W$**：$\text{Shape} = [C_{\text{out}}, C_{\text{in}}, K_h, K_w]$
- **输出特征图 $Y$**：$\text{Shape} = [B, C_{\text{out}}, H_{\text{out}}, W_{\text{out}}]$

---

## 2. NCHW vs NHWC 内存物理分布对比

数据在 DRAM 中的物理排列顺序决定了底层加速算子的设计：

- **NCHW (PyTorch 默认)**：
  - 物理排列：$R_0, R_1, \dots, R_N \to G_0, G_1, \dots, G_N \to B_0, B_1, \dots, B_N$。
  - 适合通用 CPU 上的 Channel 级导数与 Pooling 归约。
- **NHWC (TensorFlow / ARM NEON 4-way 打包友好)**：
  - 物理排列：$(R_0, G_0, B_0) \to (R_1, G_1, B_1) \to \dots$ (Packed Pixel)。
  - 连续内存中天然聚集了 4 个 Channel，一次 `vld1q_f32` 指令直接载入全部 4 通道，对 ARM NEON SIMD 硬件极其友好！

---

## 3. 实战演练：纯 NumPy 手写 Dense 与 Conv2D 前向传播

我们编写 Python 代码，用纯 NumPy 模拟实现 PyTorch 风格的 `LinearLayer` 与 `Conv2DLayer` 前向传播逻辑。

```python
import numpy as np

class NumpyLinearLayer:
    """ 模拟 PyTorch nn.Linear(in_features, out_features) """
    def __init__(self, in_features: int, out_features: int):
        # 权重 Shape: [out_features, in_features]
        self.weight = np.random.normal(0, 0.1, size=(out_features, in_features)).astype(np.float32)
        self.bias = np.zeros((out_features,), dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x Shape: [Batch, in_features]
        # Y = X · W^T + b -> [Batch, out_features]
        return np.matmul(x, self.weight.T) + self.bias

class NumpyConv2DLayer:
    """ 模拟 PyTorch nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0) """
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3):
        self.in_c = in_c
        self.out_c = out_c
        self.k = kernel_size
        # 权重 Shape: [out_channels, in_channels, K, K]
        self.weight = np.random.normal(0, 0.1, size=(out_c, in_c, kernel_size, kernel_size)).astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x Shape: [Batch, InC, H, W]
        b, c, h, w = x.shape
        h_out = h - self.k + 1
        w_out = w - self.k + 1
        
        y = np.zeros((b, self.out_c, h_out, w_out), dtype=np.float32)
        
        # 模拟滑动窗口卷积计算
        for oc in range(self.out_c):
            for ic in range(self.in_c):
                for i in range(h_out):
                    for j in range(w_out):
                        patch = x[:, ic, i:i+self.k, j:j+self.k]
                        y[:, oc, i, j] += np.sum(patch * self.weight[oc, ic], axis=(-2, -1))
        return y

if __name__ == "__main__":
    print("=== NumPy 纯代码神经网络层前向传播模拟 ===")
    
    # 1. 测试全连接层
    dense = NumpyLinearLayer(in_features=128, out_features=64)
    dummy_x_dense = np.random.normal(0, 1.0, size=(4, 128)).astype(np.float32)
    y_dense = dense.forward(dummy_x_dense)
    print(f"1. Linear 层: Input {dummy_x_dense.shape} -> Output {y_dense.shape}")
    
    # 2. 测试卷积层
    conv = NumpyConv2DLayer(in_c=3, out_c=16, kernel_size=3)
    dummy_x_conv = np.random.normal(0, 1.0, size=(1, 3, 28, 28)).astype(np.float32)
    y_conv = conv.forward(dummy_x_conv)
    print(f"2. Conv2D 层: Input {dummy_x_conv.shape} -> Output {y_conv.shape}")
```

---

## 4. 思考与课后练习

### 思考题 1：卷积层参数量手算
对于一个 `nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3)` 卷积层（不带 bias）：
* **请手算**：该层总共包含多少个浮点数参数？在 FP32 精度下占用多少 KB 显存？

### 思考题 2：Im2col 矩阵化思想
上述代码中的四重 `for` 循环卷积速度极慢。
* 预习：如何利用 **Im2col (Image to Column)** 操作将 4D 卷积重排转换为标准的 2D 矩阵乘法 (GEMM) 以享用矢量化加速？

---

> [!TIP]
> **本节小结**：
> 深入理清 **Linear `[Out, In]`** 与 **Conv2D `[Out, In, K, K]`** 的 Shape 物理意义，掌握 NCHW/NHWC 布局，是看懂网络结构与后端算子实现的基础。
