# AI Edge Engineer 进阶计划 (12周全阶段索引)

本计划旨在将有着多年移动端开发经验的工程师（如 8 年经验），培养成为具备端侧模型优化、部署能力的 AI 边缘计算专家。

> [!IMPORTANT]
> **统一实战目标：端侧智能车辆坏点/缺陷检测系统**
> 本计划的全部理论与实战练习都将围绕一个核心项目展开——**“端侧实时车辆缺陷检测与智能评估系统”**。
> * **核心目标**：在移动端设备（iOS/Android）或边缘计算芯片上，实现实时（>30 FPS）的车辆坏点（划痕、凹陷、破损）自动检测，并由端侧大模型智能体（Local LLM Agent）生成结构化的定损与维修建议报告。
> * **关键技术栈**：YOLOv8-Nano / YOLOv10-Nano, MNN/NCNN 推理引擎, ARM NEON 汇编优化, NDK/Swift Bridging, Qwen-2.5-0.5B/Llama-3.2-1B, Unified Memory 优化。

> [!NOTE]
> **知识图谱**：本进阶计划基于认知心理学的“认知图式”理论设计，包含从“基础表示”到“同化压缩”，再到“硬件顺应”与“系统交互”的全链路知识演进。详细的知识图谱拓扑图及模块拆解，请参考项目中的：[AI Edge 知识图谱](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/knowledge_graph.md)。


## 阶段概览

### [第一阶段：基础与架构 (Week 1-3)](phase1/overview.md)
**目标**：掌握张量计算底层数学、图像处理前处理与 Transformer/CV 架构基础。
- [Overview: 阶段目标与核心里程碑](phase1/overview.md)
- [Week 1: NumPy 基础与图像张量表示](phase1/week1/overview.md)
- [Week 2: Transformer 架构与 CV 基础](phase1/week2/overview.md)
- [Week 3: 推理机制与访存瓶颈](phase1/week3/overview.md)

### [第二阶段：模型压缩与引擎 (Week 4-7)](phase2/overview.md)
**目标**：掌握 YOLO 目标检测模型与大模型量化技术，以及端侧推理引擎优化。
- [Overview: 阶段目标与核心里程碑](phase2/overview.md)
- [Week 4: 量化基础与数值模拟](phase2/week4/overview.md)
- [Week 5: YOLOv8-Nano PTQ 与 LLM 进阶量化](phase2/week5/overview.md)
- [Week 6: 推理引擎 (MNN/NCNN) 深度拆解](phase2/week6/overview.md)
- [Week 7: 底层算子 (NEON) 优化实战](phase2/week7/overview.md)

### [第三阶段：集成与应用 (Week 8-10)](phase3/overview.md)
**目标**：打通端侧实时相机流推理管道，集成本地定损大模型 Agent。
- [Overview: 阶段目标与核心里程碑](phase3/overview.md)
- [Week 8: 移动端相机流与 NCNN/MNN 推理搭建](phase3/week8/overview.md)
- [Week 9: 多模型显存共存管理与内存调优](phase3/week9/overview.md)
- [Week 10: 本地智能定损 Agent 逻辑与功能实现](phase3/week10/overview.md)

### [第四阶段：调优与终面 (Week 11-12)](phase4/overview.md)
**目标**：优化实时检测帧率（FPS），应对发热降频，整理并发布带 Benchmark 的 GitHub 开源作品集。
- [Overview: 阶段目标与核心里程碑](phase4/overview.md)
- [Week 11: 极限性能调优与发热降频压测](phase4/week11/overview.md)
- [Week 12: 作品集总结与面试冲刺](phase4/week12/overview.md)


---

> [!TIP]
> **学习建议**：
> 1. **每日必做**：不论忙碌与否，坚持完成当天的核心任务并在 README 中打卡。
> 2. **拒绝盲目搜索**：遇到问题优先查看推理引擎源码或论文原文。
> 3. **形成资产**：将所有代码直接与各阶段文档协同放置在对应的阶段文件夹中。

祝你 12 周后破茧成蝶！