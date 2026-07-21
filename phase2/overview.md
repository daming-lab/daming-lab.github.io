# Phase 2: 模型压缩与引擎 (Model Compression & Inference Engines)

## 阶段目标
这是移动端工程功力发挥最大价值的阶段。你将学习如何通过量化与剪枝技术，将 YOLOv8-Nano 检测模型以及轻量定损大语言模型“塞进”资源受限的边缘设备，并深入推理引擎底层，研究算子如何在 ARM 架构上达到极致速度。

## 核心里程碑
1. **量化实战体系**：从 YOLO 检测模型的 PTQ INT8 对称量化与校准，到进阶大模型的 AWQ/GPTQ，掌握精度与速度的平衡艺术。
2. **推理引擎拆解**：剖析 MNN/NCNN 与 llama.cpp 的架构设计，理解计算图优化（如 YOLO 中的 Conv+BN+ReLU 融合）与内存池管理。
3. **底层算子优化**：手写 ARM NEON 指令集代码对矩阵乘法（GEMM）或图像双线性插值进行物理加速，理解 SIMD 寄存器级优化。

## 技术重点
- **数值精度**：FP32 -> FP16 -> INT8 (YOLOv8) -> INT4 (Qwen2.5) 的全链路压缩与 mAP/困惑度（PPL）评估。
- **计算图优化**：算子融合 (Operator Fusion)、常量折叠、无拷贝内存重用机制。
- **硬件加速**：ARM NEON 寄存器并行、L1/L2 缓存分块（Tiling）对齐、指令流水线优化。


---
**详细日程**：
- [Week 4: 量化基础与数值模拟](./week4/overview.md)
- [Week 5: 进阶量化与大模型优化](./week5/overview.md)
- [Week 6: 推理引擎深度拆解](./week6/overview.md)
- [Week 7: 底层算子优化实战](./week7/overview.md)
