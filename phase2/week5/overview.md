# Week 5 Overview: YOLOv8-Nano PTQ 与 LLM 进阶量化

本周我们将攻克端侧大模型与 CV 推理中真正的“难啃”部分。你将学习如何将上一周掌握的量化原理，实际应用在车辆检测 YOLOv8-Nano 模型的 INT8 训练后量化（PTQ），以及本地大语言模型的先进低比特量化（AWQ/GPTQ/GGUF）中。

## 本周目标
1. **YOLOv8-Nano PTQ 实践**：使用 MNN/NCNN 提供的校准工具对车辆坏点检测模型进行 INT8 PTQ 转换与 mAP 精度对齐。
2. **细粒度与激活量化**：掌握 Per-Channel 量化，理解 SmoothQuant 如何通过“数学乾坤大挪移”解决激活值离群点。
3. **大模型先进量化**：深度理解 AWQ 与 GPTQ 算法，掌握保护重要 1% 权重以及利用二阶泰勒展开减少量化误差的方法。
4. **极致压缩与分发**：理解 GGUF 等工业级端侧大模型打包分发格式，掌握 GGUF-INT4 压缩的底层组织结构。

## 每日学习路径
- [Day 29: Per-Channel vs Per-Tensor 量化](day29.md)
- [Day 30: SmoothQuant：激活值的“乾坤大挪移”](day30.md)
- [Day 31: AWQ 算法：保护最重要的 1% 权重](day31.md)
- [Day 32: GPTQ 算法：基于 Hessian 矩阵的重构](day32.md)
- [Day 33: INT4 与 NF4 特效存储](day33.md)
- [Day 34: GGUF 格式解析与端侧分发](day34.md)
- [Day 35: 复盘：量化方案的架构选型对比](day35.md)

---
**本周产出**：一份详细的技术报告，对比不同量化算法对 7B 模型精度的潜在影响。
