# Week 11 Overview: 极限性能调优与发热降频压测

本周我们将进入端侧车辆坏点检测系统的“最后修磨”阶段。相机流的持续运行对功耗和散热是极大的挑战，你将学习如何挖掘并消除系统推理中的延迟，并针对发热降频（Thermal Throttling）实施优化策略。

## 本周目标
1. **全链路剖析**：掌握 `Systrace` (Android) 和 `Instruments` (iOS) 专业性能分析工具，量化 YOLO 推理与 NMS 耗时。
2. **热量与功耗平衡**：量化 AI 持续运行对电量的消耗，掌握避免 CPU/GPU 过热降频导致检测帧率突降的应对策略。
3. **显存碎片与并发优化**：优化 YOLO 与大模型并发时的显存占用，利用算子融合与 Shared Buffer 压榨每一兆空间。
4. **稳定性压测**：进行长时间运行下的内存与显存泄漏检测（Instruments Leak / Memory Profiler），保证 App 不闪退。

## 每日学习路径
- [Day 71: Android Systrace 与性能打点分析](day71.md)
- [Day 72: iOS Instruments：从 CPU 到 GPU 的全量监控](day72.md)
- [Day 73: 功耗分析：如何量化 AI 推理的耗电量](day73.md)
- [Day 74: 热管理与降频 (Throttling) 应对方案](day74.md)
- [Day 75: 内存碎片收集与共享显存优化](day75.md)
- [Day 76: 长时间稳定性测试 (Stress Test) 手段](day76.md)
- [Day 77: 复盘：一份生产级性能调优报告模板](day77.md)

---
**本周产出**：一份详尽的性能调优 Checklist，以及对你手写模型的一次全方位性能压测数据。
