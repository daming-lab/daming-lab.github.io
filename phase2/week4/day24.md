# Day 24: KL 散度与量化校准原理

## 今日目标
理解如何在量化过程中寻找“最佳截断点”以保留模型分布。

## 详细任务

### 1. 为什么需要校准 (Calibration)? (45 min)
- **发现问题**：简单的 Min-Max 会被极少数离群值（Outliers）带偏，导致大部分数值挤在一起。
- **核心逻辑**：放弃极少量离群值，换取大部分数据的量化精度。

### 2. KL 散度与信息熵 (60 min)
- **概念**：Kullback-Leibler Divergence，衡量两个分布（FP32 vs Quantized）的差异。
- **任务**：阅读 TensorRT 的量化白皮书中关于 KL 散度校准的部分。

### 3. 实战练习 (60 min)
- **任务**：实现一个简易的 Histgram (直方图) 校准。
    - 统计数据的分布频率。
    - 尝试不同的 $T$ (Threshold)，计算量化后的分布与原分布的 KL 散度。
    - 寻找使 KL 散度最小的那个 $T$。

## 推荐阅读
- [TensorRT Quantization Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#quantization-concepts)

---
> [!NOTE]
> 记录下你的实验结果。你会发现去掉前 0.1% 的离群值，能让剩下的 99.9% 数据的量化信噪比提升数倍。
