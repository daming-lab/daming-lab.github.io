# Day 30: SmoothQuant：激活值的“乾坤大挪移”

## 今日目标
攻克激活层难以量化的核心难题。

## 详细任务

### 1. 激活层离群值挑战 (45 min)
- **痛点**：激活层存在系统性的“尖刺”（Spikes），导致量化极其困难。
- **思路**：能否把激活层的这部分“难度”推给权重层？

### 2. 数学等价变换 (60 min)
- **公式拆解**：$Y = (X \text{diag}(1/s))( \text{diag}(s) W)$。
- **任务**：计算使 $X$ 和 $W$ 同样易于量化的最优平滑系数 $s$。

### 3. 实战练习 (60 min)
- **任务**：模仿 SmoothQuant。
    - 生成模拟激活值 $X$ 与权重 $W$。
    - 计算平滑系数。
    - 对比变换前后，将 $X$ 进行 INT8 量化的精度提升。

## 推荐阅读
- [SmoothQuant: Accurate and Efficient Post-Training Quantization](https://arxiv.org/abs/2211.10438)

---
> [!IMPORTANT]
> 理解“数学等价”的魅力：在推理前对模型权重做一次预处理，换取推理时激活层量化的稳定性。
