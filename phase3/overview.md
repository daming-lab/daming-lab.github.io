# Phase 3: 集成与应用 (Edge Deployment & AI Logic)

## 阶段目标
将优化后的 YOLO 检测模型与轻量级大模型真正跑在移动设备上，并实现两个模型的深度协同。你将处理多媒体相机流的接入、复杂的跨平台原生调用（JNI/Swift Bridging），以及如何通过 Agent 逻辑将缺陷检出信息转化为结构化的车辆损伤评估报告。

## 核心里程碑
1. **实时相机流推理**：在 Android (NDK/CMake/CameraX) 与 iOS (Swift/AVFoundation) 上打通图像帧获取到 MNN/NCNN 推理的渲染闭环，实现 YOLO 坏点检测框的实时绘制。
2. **多模型协同与显存控制**：掌握 Unified Memory (iOS) 与 NDK 堆外内存管理，优化 YOLO（持续运行）与本地定损大模型（触发式运行）并存时的峰值显存，避免被系统 OOM。
3. **端侧定损 Agent 实现**：编写本地 Agent 逻辑，在 YOLO 检出车辆划痕/凹陷等坏点后，提取严重程度，利用端侧 LLM（如 Qwen2.5/Llama3.2）自动调用本地 API 并生成定损报告。

## 技术重点
- **高性能多媒体链路**：YUV 到 RGB 图像预处理加速、图像帧内存生命周期管理（零拷贝机制）。
- **移动端混合系统架构**：C++ 底层引擎到 Java/Kotlin & Swift 上层的跨语言桥接、多线程并行推理调度。
- **端侧智能体逻辑**：结构化提示词设计（Structured Prompt Engineering）、端侧推理流式输出（Streaming）、本地工具链调用。


---
**详细日程**：
- [Week 8: 模型转换与端侧环境搭建](./week8/overview.md)
- [Week 9: 系统集成与内存管理](./week9/overview.md)
- [Week 10: AI 逻辑与应用功能实现](./week10/overview.md)
