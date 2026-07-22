# Week 5 Overview: YOLOv8-Nano PTQ 与 LLM 进阶量化

本周我们将攻克端侧大模型与 CV 推理中真正的“难啃”部分。你将学习如何将上一周掌握的量化原理，实际应用在车辆检测 YOLOv8-Nano 模型的 INT8 训练后量化（PTQ），以及本地大语言模型的先进低比特量化（SmoothQuant/AWQ/GPTQ/GGUF）中。

## 本周目标
1. **细粒度量化**：掌握 Per-Channel vs Per-Tensor 量化在 YOLO 卷积层的差异。
2. **激活值平移**：理解 SmoothQuant 如何通过“数学乾坤大挪移”平移激活值离群点。
3. **先进 LLM 量化**：掌握 AWQ 保护最重要 1% 显着权重以及 GPTQ 基于 Hessian 矩阵二阶补偿。
4. **极致存储分发**：理解 INT4 位打包、NF4 正态分位数以及 GGUF 二进制模型头解析。

## 每日学习路径
- [Day 29: Per-Channel vs Per-Tensor 量化](day29.md)
- [Day 30: SmoothQuant：激活离群点的“乾坤大挪移”](day30.md)
- [Day 31: AWQ 算法：激活感知保护 1% 显着权重](day31.md)
- [Day 32: GPTQ 算法：基于 Hessian 矩阵的二阶重构](day32.md)
- [Day 33: INT4 位打包与 NF4 特效存储](day33.md)
- [Day 34: GGUF 二进制解析与端侧分发](day34.md)
- [Day 35: 复盘：量化方案的架构选型决策树](day35.md)

---
**本周产出**：一份关于端侧模型量化选型的技术决策树与 GGUF 二进制解析器。
