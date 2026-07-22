# Day 63: 复盘：移动端 AI 桥接层设计规范

恭喜你完成了 **Phase 3 Week 9（多模型显存共存管理与内存调优）** 的全部 7 天学习！

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，Week 9 的目标是带你解决移动端最棘手的系统级工程问题：如何在受限的物理显存下实现 YOLO 检测与定损大模型的零拷贝数据传递、多线程 CPU 绑核以及 OOM 崩溃防护。

今天我们将汇总生产级 C++ 桥接层文件 `NativeBridge.cpp` 的设计规范，并完成本周的复盘。

---

## 1. 生产级 NativeBridge 架构设计规范

一个优秀的移动端 AI 桥接层（NativeBridge）应当遵循 **门面模式（Facade Pattern）与单例模式（Singleton Pattern）**，将底层 MNN / NCNN / llama.cpp 引擎的繁琐细节彻底隐藏在 C++ 层之后。

```mermaid
graph TD
    subgraph UI_Layer["上层 应用层 (Java / Kotlin / Swift)"]
        AndroidUI["Android App (CameraX / JNI)"]
        iOSUI["iOS App (AVFoundation / Swift)"]
    end

    subgraph Bridge_Layer["中间 生产级 NativeBridge 接口层 (C 风格头文件)"]
        NativeAPI["NativeBridge.h / NativeBridge.cpp<br/>(统一 C 风格函数导出, 线程安全单例)"]
    end

    subgraph Engine_Layer["底层 引擎与算子层"]
        YOLO_Eng["YOLO 引擎 (NCNN/MNN)<br/>(ARM NEON 加速 + Letterbox)"]
        LLM_Eng["LLM 引擎 (llama.cpp/MNN-LLM)<br/>(BPE Tokenizer + 显存换出)"]
    end

    AndroidUI & iOSUI --> NativeAPI
    NativeAPI --> YOLO_Eng & LLM_Eng
```

---

## 2. 生产级 `NativeBridge.h` 标准接口声明

这份规范头文件定义了跨 Android NDK 与 iOS Swift 通用的统一 C 接口规范：

```cpp
// NativeBridge.h - 生产级移动端 AI 桥接层统一 C 接口规范
#ifndef NATIVE_BRIDGE_H
#define NATIVE_BRIDGE_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// 坏点检测框数据结构
typedef struct {
    float x1, y1, x2, y2;
    float score;
    int label_id;
} NativeBBox;

// 1. 全局引擎初始化与卸载
bool NativeBridge_Init(const char* model_dir_path);
void NativeBridge_Release();

// 2. YOLO 实时图像帧检测 (零拷贝传入 DirectBuffer / CVPixelBuffer 指针)
int NativeBridge_DetectFrame(
    const uint8_t* frame_bytes, 
    int width, 
    int height, 
    NativeBBox* out_boxes, 
    int max_boxes
);

// 3. 端侧 LLM Agent 流式回调函数指针类型定义
typedef void (*StreamTokenCallback)(const char* token_text, bool is_finished, void* user_data);

// 4. 触发 LLM 生成定损报告
bool NativeBridge_GenerateAssessmentReport(
    const char* prompt_json, 
    StreamTokenCallback callback, 
    void* user_data
);

#ifdef __cplusplus
}
#endif

#endif // NATIVE_BRIDGE_H
```

---

## 3. Phase 3 Week 9 复盘自测 5 问（附标准答案）

1. **问：在 Android JNI 中，为什么使用 `DirectByteBuffer` + `GetDirectBufferAddress` 比传统 `GetByteArrayElements` 快得多？**
   - *答*：因为 `DirectByteBuffer` 申请在 JVM 堆外物理内存中。调用 `GetDirectBufferAddress` 能够让 C++ 直接拿到物理首地址，实现 0 字节拷贝，消除了从 Java 堆向 Native 堆的内存复制与频繁 GC 卡顿。
2. **问：在 iOS Swift 中使用 `UnsafeRawPointer` 将内存传给 C++ 时，为什么必须在 `withUnsafeBytes` 闭包作用域内部完成调用？**
   - *答*：因为 `withUnsafeBytes` 闭包提供了强内存安全保护。指针仅在闭包执行期间保证有效，离开闭包后指针将被安全撤销，防止指针逃逸（Pointer Escape）导致悬空指针崩溃。
3. **问：预处理中的 Letterbox 算法相比直接强制缩放 (Direct Stretch) 核心优势是什么？**
   - *答*：Letterbox 采用保持原始宽高比（Aspect Ratio）进行等比例缩放并补齐灰色 `114` 边界，避免了图像因强制拉伸导致的形变失真，确保了 YOLO 检测框的位置精度。
4. **问：端侧大模型在流式输出（Streaming Print）中，为什么需要一个 UTF-8 字符解码缓冲池？**
   - *答*：因为中文等多字节字符在 UTF-8 中占用 3 个字节。自回归生成的单个 Token 可能会将一个汉字的字节截断在两次输出中。缓冲池凑齐完整的 UTF-8 字节序列后再行解码，彻底避免了 UI 乱码。
5. **问：为什么在 8 核 ARM 芯片上（4 小核 + 4 大核），OpenMP 的线程数必须填 4 而不能填 8？**
   - *答*：根据木桶短板效应，如果开 8 线程，运行在大核上的快线程必须强行挂起停顿等待运行在小核上的慢线程。填 4 线程配合 `sched_setaffinity` 锁死在大核上，整体推理速度反而快 2 倍以上。

---

> [!TIP]
> **本周小结**：
> 掌握 JNI/Swift 零拷贝指针传递、Letterbox NEON 预处理、CPU 大核绑核与 Safe Reboot 容错，你就打通了移动端 AI 生产级 C++ 桥接层的所有核心动脉。
