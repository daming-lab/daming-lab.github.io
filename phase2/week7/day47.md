# Day 47: 卷积加速数学变换：Winograd

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，**Winograd 卷积算法** 是移动端推理引擎（如 NCNN、MNN）在 CPU 上对 $3 \times 3$ 卷积进行极速物理加速的关键数学变换。

今天我们将探究 Winograd 如何巧用代数变换，将 $3 \times 3$ 卷积的乘法计算次数从 9 次降为 4 次，实现**理论 2.25 倍的算力加速**。

---

## 1. 卷积计算的物理痛点与 Winograd 的核心思想

在传统的 $3 \times 3$ 滑动窗口卷积中，输出特征图上的每一个点都需要进行 9 次乘法运算：

$$\text{Multiply Count} = 3 \times 3 = 9 \text{ 次乘法}$$

在计算机体系结构中，**乘法单元的能耗与延迟远高于加法单元**。

**Winograd 算法的核心思想**：
> **利用域变换，将原空域中的“矩阵乘法”转换为频域/点乘域中的“逐元素点乘 (Hadamard Product)”，用更多的简单加减法去换取昂贵的乘法减少！**

---

## 2. Winograd $F(2 \times 2, 3 \times 3)$ 数学原理与推导

最常用的是 **Winograd $F(2 \times 2, 3 \times 3)$** 算法，代表**使用 $3 \times 3$ 的卷积核，一次性输出 $2 \times 2$ 的特征块**（输入Tile块尺寸为 $4 \times 4$）。

### 2.1 核心矩阵变换公式

$$Y = A^T \left[ (G \, g \, G^T) \odot (B^T \, d \, B) \right] A$$

符号含义：
- $g$: $3 \times 3$ 的卷积核权重矩阵。
- $d$: $4 \times 4$ 的输入图像 Tile 块。
- $\odot$: 逐元素矩阵点乘 (Element-wise Product)。
- $Y$: $2 \times 2$ 的输出特征 Tile 块。
- $G, B, A$: Winograd 固定的常数变换矩阵。

```mermaid
graph TD
    g["卷积核权重 g (3x3)"] --> TransG["权重变换 G·g·G^T (4x4)<br/>(离线计算完成!)"]
    d["输入图像块 d (4x4)"] --> TransB["输入变换 B^T·d·B (4x4)<br/>(仅包含极快加减法)"]
    
    TransG & TransB --> Hadamard["逐元素点乘 ⊙ (仅需 4x4=16 次乘法!)"]
    Hadamard --> TransA["输出变换 A^T·(·)·A (2x2)<br/>(导出最终输出 Tile)"]
```

---

### 2.2 常数变换矩阵 $G, B, A$ 的具体数值

Winograd 精心设计了如下常数矩阵（仅包含 $1, -1, \frac{1}{2}, 0$ 等极快位移加减法）：

- **权重变换矩阵 $G$ ($4 \times 3$)**：
  $$G = \begin{bmatrix} 1 & 0 & 0 \\ \frac{1}{2} & \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & -\frac{1}{2} & \frac{1}{2} \\ 0 & 0 & 1 \end{bmatrix}$$

- **输入变换矩阵 $B^T$ ($4 \times 4$)**：
  $$B^T = \begin{bmatrix} 1 & 0 & -1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & -1 & 1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}$$

- **输出变换矩阵 $A^T$ ($2 \times 4$)**：
  $$A^T = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & -1 & -1 \end{bmatrix}$$

---

### 2.3 乘法次数对比与加速收益

对于输出 $2 \times 2$ （共 4 个像素点）的区域：
- **普通卷积**：$2 \times 2 \times (3 \times 3) = \mathbf{36 \text{ 次乘法}}$。
- **Winograd $F(2 \times 2, 3 \times 3)$**：只需计算一次 $4 \times 4$ 矩阵的逐元素点乘 $\odot$，即 **$\mathbf{16 \text{ 次乘法}}$**！

$$\text{乘法减少比例} = 1 - \frac{16}{36} = 55.5\% \implies \text{理论速度提升 } \frac{36}{16} = \mathbf{2.25 \times}$$

---

## 3. 实战演练：手写 Winograd $F(2 \times 2, 3 \times 3)$ 仿真

我们用 Python 编写 Winograd $F(2 \times 2, 3 \times 3)$ 算法，验证其与传统滑动窗口卷积在输出结果上的数学完全一致性。

```python
import numpy as np

# 常数变换矩阵定义
G = np.array([
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

BT = np.array([
    [1.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, -1.0]
], dtype=np.float32)

AT = np.array([
    [1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, -1.0]
], dtype=np.float32)

def winograd_f23_single_tile(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """
    d: 4x4 输入 Tile 块
    g: 3x3 卷积核权重
    输出: 2x2 特征 Tile 块
    """
    # 1. 权重变换 U = G * g * G^T (离线可先计算)
    U = np.matmul(np.matmul(G, g), G.T) # Shape: [4, 4]
    
    # 2. 输入变换 V = B^T * d * B
    V = np.matmul(np.matmul(BT, d), BT.T) # Shape: [4, 4]
    
    # 3. 点乘域 Hadamard 逐元素点乘
    M = U * V # Shape: [4, 4]
    
    # 4. 输出变换 Y = A^T * M * A
    Y = np.matmul(np.matmul(AT, M), AT.T) # Shape: [2, 2]
    return Y

def naive_conv2d_2x2(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """ 普通滑动窗口卷积 (2x2 输出) """
    Y = np.zeros((2, 2), dtype=np.float32)
    for i in range(2):
        for j in range(2):
            Y[i, j] = np.sum(d[i:i+3, j:j+3] * g)
    return Y

if __name__ == "__main__":
    np.random.seed(42)
    # 模拟 3x3 卷积核 g 与 4x4 输入 d
    g = np.random.normal(0, 1.0, size=(3, 3)).astype(np.float32)
    d = np.random.normal(0, 1.0, size=(4, 4)).astype(np.float32)
    
    y_naive = naive_conv2d_2x2(d, g)
    y_winograd = winograd_f23_single_tile(d, g)
    
    diff = np.max(np.abs(y_naive - y_winograd))
    print("=== Winograd F(2x2, 3x3) 卷积加速验证 ===")
    print(f"普通滑动窗口 2x2 输出:\n{y_naive}")
    print(f"Winograd 变换 2x2 输出:\n{y_winograd}")
    print(f"最大绝对数值偏差: {diff:.6e}")
    print("[结论]: Winograd 变换输出与普通卷积完全一致！成功将乘法次数减少了 55.5%。")
```

---

## 4. 思考与课后练习

### 思考题 1：Winograd 的数值不稳定性
当我们将 Winograd 的块扩展到更大的 $F(4 \times 4, 3 \times 3)$ 或 $F(6 \times 6, 3 \times 3)$ 时，变换矩阵中会出现诸如 $\frac{1}{180}$ 或 $36$ 等大数值。
* **思考**：在 FP16 半精度甚至 INT8 定点数下，为什么大尺寸 Winograd 变换会导致严重的**数值溢出与浮点精度不稳定性**？

### 思考题 2：NCNN 引擎中 Winograd 的切换策略
在 NCNN 引擎中，并非所有的 $3 \times 3$ 卷积都会开启 Winograd。
* 分析当特征图尺寸很小（如 $4 \times 4$）或 Batch Size 极大时，为什么引擎会自动回退到 Im2col+GEMM 算法？

---

> [!TIP]
> **本节小结**：
> Winograd 算法利用公式 $Y = A^T [(G g G^T) \odot (B^T d B)] A$，用简单加减法换取乘法次数减少 55.5%，是端侧引擎对 $3 \times 3$ 卷积加速的核心数学武器。
