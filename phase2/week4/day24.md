# Day 24: KL 散度与量化校准原理

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，**量化校准（Quantization Calibration）** 是训练后量化（PTQ - Post-Training Quantization）能够保持模型精度的核心技术。

今天我们将探究为什么朴素的 Min-Max 量化会被离群点（Outliers）破坏，并深入剖析工业界（如 NVIDIA TensorRT、百度 PaddleLite、腾讯 NCNN）广泛采用的 **KL 散度（相对熵）校准算法**。

---

## 1. 为什么需要校准？—— 消除离群点 (Outliers) 灾难

在实际的神经网络中，激活值（Activation）的分布往往并不是平滑均匀的，而是呈现高斯分布或长尾分布。

```
原始 FP32 激活值分布 (长尾):
密集数据区 [-3, 3]                          极少数 Outlier (100.0)
| | | | | | | | |                                    |
-----------------------------------------------------+----
```

### 朴素 Min-Max 量化的局限：
如果我们直接采用数据中的绝对最大值 $\max(|X|) = 100.0$ 作为量化范围：

$$S = \frac{100.0}{127} \approx 0.7874$$

在区间 $[-3, 3]$ 内包含 $99.9\%$ 的核心特征数据，它们在量化时能分到的整数刻度仅为 $[-3/0.7874, 3/0.7874] \approx [-3, 3]$！
相当于 99.9% 的数据被压缩在仅有的 **7 个整数桶 (Bins)** 里，造成了极其严重的精度的丢弃与精度崩溃。

---

## 2. KL 散度 (Kullback-Leibler Divergence) 原理

为了保留 99.9% 数据的高分辨率，我们宁愿**放弃极少数的离群值（将其强制截断饱和为 127）**，从而换取大部分密集数据更高的刻度精度。

但截断阈值 $T$（Threshold）应该选在何处？选得太小会导致截断损失（Clipping Error）过大；选得太大会导致量化噪声（Quantization Noise）过大。

**KL 散度（又称相对熵）** 用于衡量两个概率分布之间的差异。假设 $P$ 是原始高精度的激活值概率分布，$Q$ 是量化再反量化后的近似概率分布：

$$D_{\text{KL}}(P \parallel Q) = \sum_{i=1}^{N} P(i) \log \left( \frac{P(i)}{Q(i)} \right)$$

- 当 $P$ 与 $Q$ 完全相同时，$D_{\text{KL}}(P \parallel Q) = 0$。
- **我们的目标**：寻找一个最佳截断阈值 $T^*$ ($T^* < \max(|X|)$)，使得量化后的分布 $Q$ 与原始分布 $P$ 的 **KL 散度最小**。

---

## 3. TensorRT 经典 KL 校准 4 步法

NVIDIA TensorRT 提出了一套极其经典的直方图 KL 散度校准算法流程：

```mermaid
graph TD
    Step1["1. 收集直方图 (Histogram)<br/>将校准集激活值切分为 2048 个 Bins"] --> Step2["2. 遍历候选阈值 T<br/>从 128 到 2048 逐步截断"]
    Step2 --> Step3["3. 仿真重构分布 Q<br/>截断 + 128 桶离散 + 扩展回 2048 桶"]
    Step3 --> Step4["4. 计算 KL 散度 D_KL(P || Q)"]
    Step4 --> Check{"遍历完成?"}
    Check -- 否 --> Step2
    Check -- 是 --> Select["选择 D_KL 最小的 T* 作为最终阈值"]
```

### 详细步骤分解：

1. **直方图收集 (Histogram Sampling)**：
   使用约 100~500 张真实校准图片（Calibration Dataset）运行模型前向传播，收集目标激活层的数值，统计成包含 2048 个小区间 (Bins) 的直方图分布 $P$。
2. **遍历候选阈值 $T$**：
   设截断位置在第 $i$ 个 Bin（$i \in [128, 2048]$），该位置对应的真实数值即为候选阈值 $T$。超出 $i$ 的数值全被截断归并到第 $i$ 个 Bin。
3. **量子重构与离散化分布 $Q$**：
   - 将区间 $[0, i]$ 的直方图分布量化到 128 个量化桶（INT8 空间）。
   - 将这 128 个桶重新反扩展（Expand / Quantize-Dequantize）映射回 2048 个 Bin 的空间中，生成与 $P$ 维度相同的重构分布 $Q$。
4. **寻找最小 $D_{\text{KL}}$**：
   计算 $D_{\text{KL}}(P_{[0:i]} \parallel Q)$。遍历所有 $i$，找到使 $D_{\text{KL}}$ 达到极小值的那个 $T^*$，则该层的最终 Scale 计算为：

$$S = \frac{T^*}{127}$$

---

## 4. 实战演练：手写 KL 散度直方图校准器

我们用 Python/NumPy 手写一个简易版 KL 直方图校准器，观察其在带有大 Outliers 的分布上的表现。

```python
import numpy as np

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """ 计算两概率分布的 KL 散度 D_KL(P || Q) """
    # 避免 log(0) 或除零
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    
    # 归一化为概率分布
    p = p / np.sum(p)
    q = q / np.sum(q)
    
    # 平滑处理 zero 概率
    mask = (p != 0)
    q = np.where(q == 0, 1e-10, q)
    p = np.where(p == 0, 1e-10, p)
    
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))

def calibrate_kl_threshold(data: np.ndarray, num_bins: int = 2048, target_bins: int = 128) -> float:
    """
    简易 TensorRT 风格 KL 散度校准算法
    """
    abs_data = np.abs(data)
    max_val = np.max(abs_data)
    
    # 1. 统计 2048 个 Bins 的直方图
    hist, bin_edges = np.histogram(abs_data, bins=num_bins, range=(0, max_val))
    
    best_kl = float('inf')
    best_threshold = max_val
    
    # 2. 从 target_bins (128) 遍历到 num_bins (2048)
    for i in range(target_bins, num_bins):
        # 截断数据 P_truncated
        p = hist[:i].copy()
        # 将超出 i 范围的数据累加到最后一个 bin (Outliers 饱和处理)
        p[-1] += np.sum(hist[i:])
        
        # 3. 模拟量化到 128 个桶并重构回 i 个桶 (生成 Q)
        num_quant_bins = target_bins
        # 简单将 i 个 Bins 重采样归并到 128 个桶
        quant_bins = np.zeros(num_quant_bins)
        scale_ratio = i / num_quant_bins
        
        for j in range(i):
            target_idx = min(int(j / scale_ratio), num_quant_bins - 1)
            quant_bins[target_idx] += p[j]
            
        # 扩展回 i 个 Bins 得到 Q
        q = np.zeros(i)
        for j in range(i):
            target_idx = min(int(j / scale_ratio), num_quant_bins - 1)
            # 平均分配
            q[j] = quant_bins[target_idx] / scale_ratio
            
        # 4. 计算 KL 散度
        kl = kl_divergence(p, q)
        
        if kl < best_kl:
            best_kl = kl
            best_threshold = bin_edges[i]

    return best_threshold

if __name__ == "__main__":
    np.random.seed(42)
    # 产生带少数大 Outliers 的长尾分布
    normal_data = np.random.normal(loc=0, scale=2.0, size=10000)
    outliers = np.array([50.0, 80.0, 95.0, -60.0]) # 极少量的离群点
    test_activation = np.concatenate([normal_data, outliers])
    
    abs_max_threshold = np.max(np.abs(test_activation))
    kl_threshold = calibrate_kl_threshold(test_activation)
    
    print("=== 量化校准算法对比 ===")
    print(f"数据总绝对最大值 (Absolute Max) : {abs_max_threshold:.2f}")
    print(f"KL 散度计算所得最优截断阈值 T*   : {kl_threshold:.2f}")
    print(f"\n[观察结果]: KL 校准自动忽略了 95.0 等离群点，将截断阈值锁定在 ~{kl_threshold:.2f}，使得 99.9% 的主体特征刻度分辨率提升了 {abs_max_threshold/kl_threshold:.1f} 倍！")
```

---

## 5. 思考与课后练习

### 思考题 1：校准集 (Calibration Dataset) 的选择偏差
在端侧部署缺陷检测模型时，如果校准集只包含了“正常无缺陷”的车辆图片，而没有包含“带有划痕凹陷”的缺陷图片：
* **思考**：量化后的模型在进行真实坏点检测时，为什么可能会出现激活值截断失效、检出率大幅下滑的问题？

### 思考题 2：权重量化为什么很少使用 KL 校准？
* 尝试解释为什么网络权重 (Weight) 通常采用简单高效的 Min-Max 或 Per-Channel 量化，而只有激活值 (Activation) 需要依赖 KL 校准。

---

> [!NOTE]
> **本节小结**：
> KL 散度校准是 PTQ 训练后量化的精髓。通过“用少数离群值的截断损失，换取大部分主体特征的高分辨率”，让 INT8 量化模型能够在几乎不损失 mAP / 准确率的情况下在端侧跑起来。
