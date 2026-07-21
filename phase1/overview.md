# Phase 1: 基础与架构 (AI Edge Foundations & Architecture)

## 阶段目标
本阶段的核心任务是打破对大模型及经典计算机视觉（CV）模型的“黑盒”认知。你将从最底层的张量计算出发，亲手复刻 Transformer 的核心组件，掌握图像与文本张量在内存中的表示，并理解制约端侧推理性能的物理瓶颈。

## 核心里程碑
1. **NumPy 深度工程化与图像处理**：摆脱 Python 循环，掌握矢量化计算、内存布局（Strides）调优，以及图像张量预处理（裁剪、缩放、通道转换）。
2. **Transformer 架构拆解**：从数学公式到代码实现，完全掌握 Attention、LayerNorm 及残差连接的逻辑，对比 CNN 感受野。
3. **推理机制初探**：深入理解自回归生成过程，掌握 KV Cache 这一端侧大模型加速的“第一性原理”，并理解 CV 模型逐帧推理的特点。

## 技术重点
- **线性代数与张量直觉**：Q, K, V 投影、Softmax 数值稳定性、图像特征图（Feature Map）连续内存表达与步长。
- **性能瓶颈分析**：计算密集型 (Compute-bound) vs 访存密集型 (Memory-bound)。
- **指标体系**：TTFT (首词延迟)、TPS (吞吐量) 以及 FPS (帧率) 的物理极限推导。


---
**详细日程**：
- [Week 1: NumPy 基础与数学直觉](./week1/overview.md)
- [Week 2: Transformer 架构拆解](./week2/overview.md)
- [Week 3: 推理机制与性能瓶颈](./week3/overview.md)
