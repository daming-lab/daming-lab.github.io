# Day 56: 复盘：移动端 AI 部署环境文档

恭喜你完成了 **Phase 3 Week 8（移动端相机流与 NCNN/MNN 推理搭建）** 的全部 7 天学习！

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，Week 8 的目标是带你走出 Python 实验室环境，建立在真实 **Android (NDK/CMake) 与 iOS (Swift/ObjC++)** 设备上运行 YOLOv8 车辆缺陷检测与硬件加速的能力。

今天我们将梳理双端 AI 部署的环境映射矩阵，汇总工程避坑指南，并复盘本周的核心产出。

---

## 1. Android vs iOS 双端 AI 部署环境全景映射矩阵

| 维度 | Android 平台 | iOS 平台 |
| :--- | :--- | :--- |
| **主要 UI / 系统语言** | Kotlin / Java (运行在 ART 虚拟机) | Swift / Objective-C |
| **原生底层语言** | C++17 (通过 Android NDK 编译) | Objective-C++ (`.mm`) & Native C++ |
| **工程构建系统** | Gradle + **CMake (CMakeLists.txt)** | **Xcode Build Settings** |
| **实时相机流获取** | **CameraX `ImageAnalysis`** / NDK `ImageReader` | **AVFoundation `CMSampleBuffer`** |
| **内存帧数据结构** | `ImageProxy` (YUV420_888 / NV21) | `CVPixelBuffer` (BGRA / NV12) |
| **通用 CPU 引擎** | MNN / NCNN (`libncnn.a`, `libmnn.so`) | MNN / NCNN / llama.cpp |
| **GPU / NPU 硬件 API** | **Vulkan / OpenCL / Android NNAPI** | **Metal / MetalPerformanceShaders / CoreML (ANE)** |
| **生产级部署格式** | `.param` + `.bin` (NCNN) / `.mnn` (MNN) | `.mlpackage` (CoreML) / `.gguf` (llama.cpp) |

---

## 2. 移动端 AI 跨平台工程“避坑指南”

在真实的移动端 AI 工程落地中，以下踩坑经验非常宝贵：

```mermaid
graph TD
    Trouble1["坑点 1: Android 内存崩溃 (Signal 7 BUS_ERROR)"] --> Fix1["原因: 静态库未做 64-Byte 对齐<br/>解决: 在 CMake 中强制设置 -DANDROID_ARM_NEON=ON"]
    Trouble2["坑点 2: iOS 相机流识别偏色 (色调发紫/发绿)"] --> Fix2["原因: YUV 到 RGB 的色域转换公式错配<br/>解决: 区分 Full Range (0-255) 与 Video Range (16-235)"]
    Trouble3["坑点 3: NPU 首次启动卡顿 (Cold Start Delay)"] --> Fix3["原因: NNAPI / CoreML 在线编译计算图<br/>解决: 开启编译缓存 (Model Caching API)"]
```

---

## 3. Phase 3 Week 8 复盘自测 5 问（附标准答案）

1. **问：为什么使用 `onnx-simplifier` 对导出的 YOLO ONNX 模型进行化简是移动端部署的前置必做动作？**
   - *答*：因为原始 ONNX 经常包含大量为兼容动态 Shape 产生的冗余 `Gather`、`Unsqueeze`、`Shape` 节点。`onnx-simplifier` 通过常量折叠与恒等节点消除，消除了移动端引擎解析这些冗余节点的卡顿。
2. **问：NCNN 的 `.param` 文件中 `Conv conv1 1 1 in0 out1 0=64 1=3` 里的 `0=64` 代表什么？**
   - *答*：代表该卷积算子的 `Key=Value` 超参数设置，其中 `0` 代表输出通道数 (Output Channels)，`64` 代表输出 64 个 Feature Maps。
3. **问：为什么 Android 平台上的 AI 相机流处理必须使用 NDK C++ 而不能用纯 Java？**
   - *答*：Java 运行在 ART 虚拟机中，频繁创建字节数组会触发垃圾回收（GC）导致帧率卡顿；且 ARM NEON 矢量加速指令与内存零拷贝无法在 Java 层高效下发。
4. **问：iOS 的 Swift 为什么要通过 Objective-C++ (`.mm`) 文件作为桥接门面来调用 C++ 推理引擎？**
   - *答*：因为在 Swift 早期规范中无法直接引用和管理 C++ 复杂类对象的指针生命周期。ObjC++ (`.mm`) 支持同时书写 ObjC 语法与 C++ 代码，充当了完美的转换门面。
5. **问：苹果 CoreML 的 `ComputeUnits` 设置为 `.cpuAndNeuralEngine` 有什么工程收益？**
   - *答*：强制限制模型仅在 CPU 和 ANE (Apple Neural Engine) 上运行，禁止调用 GPU，从而极大地降低了移动设备在持续相机流识别时的功耗与发热。

---

> [!TIP]
> **本周小结**：
> 掌握 Android NDK / CMake 与 iOS Xcode / ObjC++ 桥接环境，是在移动端真实运行 YOLO 车辆缺陷检测与 NPU 加速的关键门槛。
