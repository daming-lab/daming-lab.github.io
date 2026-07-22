# Day 53: iOS Xcode 与 C++ 桥接环境搭建

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，对于苹果 iOS 平台，应用程序的 UI 与相机流水线通常采用 Swift 开发。为了将基于 C++ 的推理引擎（如 MNN、NCNN、llama.cpp）嵌入 iOS 应用中，我们需要搭建高效的 **Swift / Objective-C++ 桥接环境**。

今天我们将探究 iOS 的三层桥接架构、Xcode 工程配置，以及如何从 AVFoundation 相机流高效提取 `CVPixelBuffer` 供 C++ 引擎推理。

---

## 1. iOS 跨语言三层桥接架构

Swift 无法直接管理 C++ 复杂对象的生命周期。工业界标准的 iOS AI 架构采用了 **Objective-C++ (`.mm`) 作为门面桥接层（Facade Pattern）**：

```mermaid
graph LR
    SwiftApp["Swift UI & AVFoundation<br/>(相机流获取 CMSampleBuffer)"] --> BridgingHeader["Xcode 桥接头文件<br/>(-Bridging-Header.h)"]
    BridgingHeader --> ObjCPP["Objective-C++ 门面类 (.mm)<br/>(包裹 C++ 对象的包装器 Wrapper)"]
    ObjCPP --> NativeEngine["Native C++ 推理引擎<br/>(MNN / NCNN / Metal GPU Core)"]
```

### 三层分工：
1. **Swift 层**：负责 iOS UI 视图、AVFoundation 相机流调度与权限申请。
2. **Objective-C++ 桥接层 (`.mm` 文件)**：可以使用 Swift 调用的 ObjC 接口，同时在其内部能直接书写原生 C++ 代码（包含 `#include <MNN/Interpreter.hpp>`）。
3. **C++ 核心层**：完全平台无关的 C++ 引擎与算子逻辑。

---

## 2. AVFoundation 相机流与 `CVPixelBuffer` 获取

在 iOS 中，相机流通过 `AVCaptureSession` 获取，代理回调函数为：

```swift
func captureOutput(
    _ output: AVCaptureOutput, 
    didOutput sampleBuffer: CMSampleBuffer, 
    from connection: AVCaptureConnection
) {
    // 1. 从 CMSampleBuffer 中提取底层图像内存块 CVPixelBuffer
    guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    
    # 2. 锁定像素内存基地址
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    
    # 3. 将 CVPixelBuffer 指针传给 ObjC++ 桥接类
    let results = yoloDetectorBridge.detectPixelBuffer(pixelBuffer)
}
```

---

## 3. Xcode 工程与库链接配置

在 Xcode 工程中链接 C++ 推理引擎：

1. **设置 Build Settings**：
   - `Other Linker Flags`: 增加 `-lc++`。
   - `Header Search Paths`: 添加 MNN / NCNN 头文件目录。
   - `Library Search Paths`: 添加 `libMNN.a` 或 `libncnn.a` 静态库目录。
2. **链接 Apple 官方硬件框架**：
   - `Metal.framework` (GPU 硬件加速)
   - `MetalPerformanceShaders.framework` (MPS 算子库)
   - `Accelerate.framework` (Apple CPU vDSP 加速)

---

## 4. 实战演练：手写 Swift 与 ObjC++ 桥接类

我们用 Python 仿真生成 iOS 工程中标准的 ObjC++ 头文件 (`.h`)、实现文件 (`.mm`) 以及 Swift 调用的接口代码。

```python
# 仿真生成 iOS 桥接类代码

objc_h_code = """// YOLODetectorBridge.h - Objective-C 接口头文件 (Swift 可直接引用)
#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>

NS_ASSUME_NONNULL_BEGIN

@interface YOLODetectorBridge : NSObject

- (instancetype)initWithModelPath:(NSString *)modelPath;
- (NSArray<NSDictionary *> *)detectPixelBuffer:(CVPixelBufferRef)pixelBuffer;

@end

NS_ASSUME_NONNULL_END
"""

objc_mm_code = """// YOLODetectorBridge.mm - Objective-C++ 混编实现文件
#import "YOLODetectorBridge.h"
#include <memory>
#include <vector>

// 引入 Native C++ 引擎头文件
namespace EdgeEngine {
    class YOLODetector {
    public:
        YOLODetector(const char* path) {}
        std::vector<float> detect(const uint8_t* bgra_ptr, int width, int height) {
            // ... Native C++ 推理逻辑 ...
            return {100.0f, 200.0f, 300.0f, 400.0f, 0.96f}; // 模拟 bbox
        }
    };
}

@implementation YOLODetectorBridge {
    std::unique_ptr<EdgeEngine::YOLODetector> _detector;
}

- (instancetype)initWithModelPath:(NSString *)modelPath {
    self = [super init];
    if (self) {
        const char *cPath = [modelPath UTF8String];
        _detector = std::make_unique<EdgeEngine::YOLODetector>(cPath);
    }
    return self;
}

- (NSArray<NSDictionary *> *)detectPixelBuffer:(CVPixelBufferRef)pixelBuffer {
    CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    
    int width = (int)CVPixelBufferGetWidth(pixelBuffer);
    int height = (int)CVPixelBufferGetHeight(pixelBuffer);
    uint8_t *baseAddress = (uint8_t *)CVPixelBufferGetBaseAddress(pixelBuffer);
    
    // 调用 Native C++ 引擎
    std::vector<float> res = _detector->detect(baseAddress, width, height);
    
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    
    // 封装为 NSDictionary 数组返回给 Swift
    return @[@{
        @"x1": @(res[0]), @"y1": @(res[1]),
        @"x2": @(res[2]), @"y2": @(res[3]),
        @"score": @(res[4])
    }];
}

@end
"""

if __name__ == "__main__":
    print("=== iOS Swift - ObjC++ - C++ 三层桥接框架构建成功 ===")
    print("1. [YOLODetectorBridge.h] 头文件代码预览:")
    print(objc_h_code[:300] + "\n...\n")
    print("2. [YOLODetectorBridge.mm] 混编文件代码预览:")
    print(objc_mm_code[:400] + "\n...\n")
```

---

## 5. 思考与课后练习

### 思考题 1：Swift 5.9 专属 C++ 互操作 (C++ Interoperability)
在 Xcode 15 / Swift 5.9 中，苹果推出了 Swift 与 C++ 直接互操作功能（无需 ObjC++ 桥接）。
* **思考**：开启 Swift C++ Interop 后，Swift 如何直接 `import NativeEngine` 实例化 C++ 类？

### 思考题 2：`CVPixelBuffer` 内存锁机制
在 ObjC++ 代码中，如果调用 `CVPixelBufferLockBaseAddress` 后忘记调用 `UnlockBaseAddress`：
* 分析由此引发的相机流帧率暴跌或系统内存死锁原因。

---

> [!TIP]
> **本节小结**：
> 掌握 **Objective-C++ (`.mm`) 桥接门面** 与 **`CVPixelBuffer` 锁机制**，是联通 Swift UI/相机流与 Native C++ AI 引擎的关键技术。
