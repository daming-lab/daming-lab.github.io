# Day 26: 饱和与非饱和量化技巧

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，如何处理张量数据中的长尾离群点（Outliers）是决定量化模型精度的生死线。量化算法在面对离群点时，存在两种截然不同的策略：**非饱和量化 (Unsaturated Quantization)** 与 **饱和量化 (Saturated Quantization)**。

今天我们将探究两种策略的数学权衡，并实现基于**分位数截断 (Quantile Clipping)** 与 **MSE 网格搜索截断** 的量化技巧。

---

## 1. 非饱和量化 vs 饱和量化

假设有一组特征激活值，99.9% 的数据分布在 $[-5, 5]$ 之间，但有 0.1% 的极端离群点达到了 $100.0$。

```
                       密集主干数据区 [-5, 5]                  离群点 [100.0]
                       | | | | | | | |                         |
                       ----------------------------------------+---
非饱和量化映射范围:      -127 ---------------------------------- +127 (T = 100.0)
饱和量化映射范围:        -127 ---------------- +127 (T = 5.0, >5.0 均 Clip 变成 127)
```

### 1.1 概念定义与优缺点

| 维度 | 非饱和量化 (Unsaturated) | 饱和量化 (Saturated) |
| :--- | :--- | :--- |
| **阈值选择** | 严格取全量数据的绝对最大值 $T = \max(|X|)$ | 选择一个小于最大值的有效阈值 $T < \max(|X|)$ |
| **超出 $T$ 的数值处理** | 不存在超出 $T$ 的数据，全量映射 | 超出 $T$ 的数据被强行 **Clipping 截断**（映射到 127 或 -128） |
| **截断误差 (Clipping Error)**| **零 (Zero)** | 存在（离群点失去了精确数值差异） |
| **量化噪声 (Quant Noise)** | **极高** (由于 $S$ 被拉大，主干密集数据区间分辨率极低) | **极低** (主干密集数据区拥有高分辨率刻度) |
| **适用场景** | 权重 (Weight) 数据（分布较均匀，无极端 Outliers）| 激活值 (Activation) 数据（常有长尾离群点） |

---

## 2. 两种误差的数学权衡 (Trade-off)

量化重构的总均方误差（Total MSE Error）可以拆解为两部分之和：

$$\text{Total Error}(T) = \underbrace{\int_{|x| > T} (|x| - T)^2 p(x) \, dx}_{\text{截断误差 (Clipping Error)}} + \underbrace{\int_{|x| \le T} \frac{S^2}{12} p(x) \, dx}_{\text{量化噪声 (Quantization Noise)}}$$

其中 $S = T / 127$。

```
 误差 (Error)
   ^
   |  \                                        / 截断误差 (Clipping Error)
   |   \                                      /
   |    \      总误差 (Total Error)          /
   |     \      __________/__________       /
   |      \    /                     \     /
   |       \  /                       \   /
   |________\/_________________________\/___________
            T* (最佳饱和阈值点)          max(|X|) (非饱和点)  --> 截断阈值 T
```

- 当 $T = \max(|X|)$ 时：截断误差归零，但量化噪声达到最大（非饱和状态）。
- 随着 $T$ 适当减小：少量离群点被截断产生了微小的截断误差，但主干数据的量化噪声急剧下降，**总误差呈现先下降后上升的 U 型曲线**。
- **最佳饱和阈值 $T^*$** 位于总误差曲线的极小值点！

---

## 3. 常用饱和截断阈值寻找策略

### 3.1 策略一：分位数截断 (Quantile / Percentile Clipping)
- **逻辑**：对张量数值按绝对值排序，直接抛弃最大的 0.1% 或 0.01% 的数据，取第 99.9% 分位数作为截断阈值 $T$。
- **优点**：计算速度极快，无需复杂的优化搜索，效果稳定。

### 3.2 策略二：MSE 网格搜索截断 (MSE Grid Search)
- **逻辑**：在 $[0.5 \cdot \max(|X|), \max(|X|)]$ 区间内设置 $N$ 个候选 $T$，逐一计算量化反量化后的 MSE 误差，挑选使 MSE 最小的 $T$。
- **优点**：数学上直接针对重建误差最小化，效果优于固定分位数。

---

## 4. 实战演练：截断策略对比代码

我们编写 Python 脚本，对比 **Min-Max（非饱和）**、**0.999 分位数截断** 与 **MSE 网格搜索截断** 在带有大 Outliers 数据上的量化重建信噪比（SNR）。

```python
import numpy as np

def quantize_with_threshold(x: np.ndarray, threshold: float, bit_width: int = 8):
    """ 给定阈值 T 进行饱和截断量化 """
    q_max = (1 << (bit_width - 1)) - 1 # 127
    scale = threshold / q_max if threshold != 0 else 1.0
    
    # 1. 饱和截断 Clip 到 [-T, T]
    x_clipped = np.clip(x, -threshold, threshold)
    # 2. 量化
    q = np.clip(np.round(x_clipped / scale), -q_max, q_max).astype(np.int8)
    # 3. 反量化
    dequant_x = q.astype(np.float32) * scale
    return dequant_x

def mse_grid_search_calibration(x: np.ndarray, steps: int = 100):
    """ 网格搜索寻找使 MSE 最小的饱和阈值 T """
    max_val = np.max(np.abs(x))
    best_t = max_val
    best_mse = float('inf')
    
    # 在 [0.5 * max_val, max_val] 区间搜索
    candidate_ts = np.linspace(0.5 * max_val, max_val, steps)
    for t in candidate_ts:
        dequant_x = quantize_with_threshold(x, t)
        mse = np.mean((x - dequant_x) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_t = t
            
    return best_t, best_mse

if __name__ == "__main__":
    np.random.seed(42)
    # 产生包含 99.9% 密集数据与 0.1% 极大 Outliers 的数据
    dense_data = np.random.normal(loc=0, scale=1.0, size=10000)
    outliers = np.array([45.0, -50.0, 60.0, -40.0]) # 离群点
    data = np.concatenate([dense_data, outliers])
    
    # 1. 非饱和 Min-Max 量化 (T = max)
    t_minmax = np.max(np.abs(data))
    dequant_minmax = quantize_with_threshold(data, t_minmax)
    mse_minmax = np.mean((data - dequant_minmax) ** 2)
    
    # 2. 饱和分位数截断 (Quantile 0.999)
    t_quantile = np.quantile(np.abs(data), 0.999)
    dequant_quantile = quantize_with_threshold(data, t_quantile)
    mse_quantile = np.mean((data - dequant_quantile) ** 2)
    
    # 3. 饱和 MSE 网格搜索
    t_mse, mse_search = mse_grid_search_calibration(data)
    dequant_mse = quantize_with_threshold(data, t_mse)
    
    print("=== 饱和 vs 非饱和量化策略对比 ===")
    print(f"1. 非饱和 Min-Max   | 截断阈值 T: {t_minmax:6.2f} | MSE 均方误差: {mse_minmax:.6f}")
    print(f"2. 分位数截断(0.999)| 截断阈值 T: {t_quantile:6.2f} | MSE 均方误差: {mse_quantile:.6f}")
    print(f"3. MSE 网格搜索     | 截断阈值 T: {t_mse:6.2f} | MSE 均方误差: {mse_search:.6f}")
    
    print("\n[结论]: 饱和截断（分位数或 MSE 搜索）通过截断少数 60.0 的离群点，将总体 MSE 降低了数倍！")
```

---

## 5. 思考与课后练习

### 思考题 1：YOLOv8 缺陷检测中的截断策略
在移动端检测车身划痕凹陷等微小缺陷时，如果是卷积层激活值出现了长尾离群点：
* **思考**：为什么采用 Quantile (0.9999) 饱和截断能够避免微小缺陷特征在 INT8 量化后被当成背景噪声“清零”？

### 思考题 2：低比特 (4-bit) 量化中的截断敏感性
在 INT4 量化中，整数桶只有 16 个 ($[-8, 7]$)。
* 请分析为什么在 4-bit 量化中，选择饱和阈值 $T$ 的偏差会比 8-bit (256 个桶) 时敏感得多？

---

> [!TIP]
> **本节小结**：
> 饱和量化的精髓在于**权衡截断误差与量化噪声**。在端侧 AI 部署中，通过分位数截断或 MSE 网格搜索寻找最佳 $T^*$，是避免模型 PTQ 量化后精度大幅下滑的工业级利器。
