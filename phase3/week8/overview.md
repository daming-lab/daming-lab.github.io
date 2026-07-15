# Week 8 Overview: 移动端相机流与 NCNN/MNN 推理搭建

本周我们将把实验室里的模型带到真实的“战场”——Android 与 iOS 移动设备。你将学习如何针对不同芯片架构转换模型，并在移动端设备上接入实时相机流，使用 MNN/NCNN 推理引擎跑通 YOLOv8-Nano 车辆坏点检测。

## 本周目标
1. **模型格式转换**：掌握 YOLO ONNX 模型向 MNN/NCNN 模型格式的转换技巧，并解决算子不兼容问题。
2. **手机环境与相机流**：搭建 Android NDK (CMake) 与 iOS Xcode 混合开发环境，接入系统相机流（CameraX / AVFoundation）。
3. **引擎推理部署**：编写 Native C++ 推理代码，打通“图像帧读取 -> 引擎前处理 -> YOLO 推理 -> 坏点检测框绘制”的实时检测闭环。
4. **异构加速调用**：理解 CPU、GPU (Vulkan/Metal) 与 NPU (NNAPI/CoreML) 的调用差异，并在真机上跑通加速推理。

## 每日学习路径
- [Day 50: ONNX 模型转换与算子检查](day50.md)
- [Day 51: MNN/NCNN 转换器使用与策略](day51.md)
- [Day 52: Android NDK 与原生 C++ 环境搭建](day52.md)
- [Day 53: iOS Xcode 与 C++ 桥接环境搭建](day53.md)
- [Day 54: NPU 加速：Android NNAPI 基础](day54.md)
- [Day 55: NPU 加速：iOS CoreML 基础](day55.md)
- [Day 56: 复盘：移动端 AI 部署环境文档](day56.md)

---
**本周产出**：一套已转换完成的模型权重集（.mnn/.param），以及在真机上运行的 HelloWorld Demo。
