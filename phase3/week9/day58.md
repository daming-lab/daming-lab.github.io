# Day 58: Swift/C++ Pointers 与内存生命周期

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，对于苹果 iOS 平台，Swift 语言设计了严格的内存安全保护机制（Safe Code），而 C++ 引擎（如 MNN / NCNN）则直接依赖原始物理指针（Unsafe Pointers）。

今天我们将探究 Swift 的 **`UnsafePointer` 工具箱**、如何优雅地零拷贝桥接 Swift 与 C++ 内存，以及应对 iOS 系统 **内存低压警告（Low Memory Warning / FOOM）** 的防护策略。

---

## 1. Swift 内存安全与 Unsafe Pointers 指针体系

为了在 Swift 中高效地将图像/张量数据指针传入 C++，Swift 提供了与 C/C++ 原始指针 1:1 对应的指针类型：

```mermaid
graph TD
    subgraph SwiftPointers["Swift 原始指针类型体系"]
        UnsafeRaw["UnsafeRawPointer<br/>(对应 C 的 const void*)"]
        UnsafeMutableRaw["UnsafeMutableRawPointer<br/>(对应 C 的 void*)"]
        UnsafeBuffer["UnsafeBufferPointer<T><br/>(对应 C 的 const T* 带 Length)"]
        UnsafeMutableBuffer["UnsafeMutableBufferPointer<T><br/>(对应 C 的 T* 带 Length)"]
    end

    subgraph MemoryBridge["零拷贝物理内存桥接"]
        SwiftPointers -- 闭包作用域 withUnsafeBytes --> DirectCPtr["C++ Native Engine (float*, uint8_t*)"]
    end
```

### 映射关系：

| C / C++ 数据类型 | Swift 对应的指针类型 | 安全访问闭包 API |
| :--- | :--- | :--- |
| `const void*` | `UnsafeRawPointer` | `withUnsafeBytes { ... }` |
| `void*` | `UnsafeMutableRawPointer` | `withUnsafeMutableBytes { ... }` |
| `const float*` (连续数组) | `UnsafeBufferPointer<Float>` | `withUnsafeBufferPointer { ... }` |
| `float*` (可写连续数组) | `UnsafeMutableBufferPointer<Float>` | `withUnsafeMutableBufferPointer { ... }` |

---

## 2. Swift 零拷贝传递 `CVPixelBuffer` 给 C++ 引擎

在 iOS AVFoundation 相机流中，使用 Swift 的 `withUnsafeBytes` 闭包可以将物理内存首地址**零拷贝**传给底层 C++ 引擎：

```swift
func processCameraFrame(pixelBuffer: CVPixelBuffer) {
    // 1. 锁定 CVPixelBuffer 内存首地址
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    // 利用 defer 确保离开作用域时 100% 解锁
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    
    // 2. 提取物理首地址
    guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
    
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
    
    // 3. 构造 Swift UnsafeRawPointer，直接零拷贝调用 C++ 门面类
    let rawPtr = UnsafeRawPointer(baseAddress)
    
    // 调用 Objective-C++ / C++ 引擎 (0 字节拷贝!)
    self.nativeBridge.detectFrame(rawPtr, width: Int32(width), height: Int32(height), bytesPerRow: Int32(bytesPerRow))
}
```

---

## 3. iOS 内存低压警告 (Low Memory Warning) 与 OOM 防护

iOS 系统与 Android 不同：**iOS 没有虚拟内存 Swap 交换页！** 一旦 App 占用的物理显存/内存超过系统阈值（iPhone 14/15 约 3GB~4GB），系统将通过 **FOOM (Foreground Out-Of-Memory)** 强制直接杀掉 App 进程。

### 防护策略：监听 `didReceiveMemoryWarning`

在多模型共存场景下（YOLO 检测模型 + 本地定损大模型）：
- **YOLO 模型**：内存占用小 (~50MB)，常驻内存。
- **本地 LLM 模型**：显存占用大 (1GB~2GB)，**懒加载 (Lazy Load) 并响应低压信号换出**。

```swift
// Swift 监听系统内存警告通知
NotificationCenter.default.addObserver(
    forName: UIApplication.didReceiveMemoryWarningNotification, 
    object: nil, 
    queue: .main
) { _ in
    print("[iOS Memory Warning]: 触发系统低压警告! 即刻调用 C++ 引擎释放非核心显存 Buffer")
    // 调用 Native C++ 接口释放大模型显存缓存
    NativeEngineBridge.shared.releaseUnusedMemoryPool()
}
```

---

## 4. 实战演练：Swift 内存视图与 C++ 交互仿真

我们用 Python 模拟 Swift `UnsafeBufferPointer` 的闭包限定生命周期与 OOM 响应机制。

```python
import numpy as np

class SwiftUnsafeBufferPointerSimulator:
    """ 模拟 Swift withUnsafeBufferPointer 作用域安全闭包 """
    def __init__(self, data_array: np.ndarray):
        self._data = data_array
        self._is_locked = False

    def with_unsafe_bytes(self, callback_func):
        """ 模拟 Swift 安全作用域: 闭包退出后指针失效 """
        self._is_locked = True
        pointer_address = self._data.ctypes.data
        print(f"  [Swift Scope]: 进入 withUnsafeBytes 闭包 | 内存物理首地址: 0x{pointer_address:x}")
        
        try:
            # 执行回调
            res = callback_func(pointer_address, len(self._data))
            return res
        finally:
            self._is_locked = False
            print("  [Swift Scope]: 离开 withUnsafeBytes 闭包 | 保护性撤销指针引用！")

def dummy_cplusplus_engine_entry(ptr_addr: int, length: int):
    """ 模拟 C++ Native 引擎函数入口 """
    print(f"    -> [C++ Native Engine]: 直接读取 Swift 传入的物理指针 0x{ptr_addr:x} (长度: {length} 字节) -> 0 字节拷贝！")
    return True

if __name__ == "__main__":
    print("=== Swift Unsafe Pointers 与 C++ 零拷贝交互仿真 ===")
    
    # 模拟相机图像数据
    dummy_image_data = np.zeros((1920 * 1080 * 4,), dtype=np.uint8)
    swift_buffer = SwiftUnsafeBufferPointerSimulator(dummy_image_data)
    
    # 调用安全闭包
    swift_buffer.with_unsafe_bytes(dummy_cplusplus_engine_entry)
```

---

## 5. 思考与课后练习

### 思考题 1：Swift 指针泄漏逃逸 (Pointer Escape)
如果在 Swift `withUnsafeBytes` 闭包内部，把 `UnsafePointer` 赋值给了全局变量 `globalPtr` 并试图在闭包外部访问：
* **思考**：为什么这会导致致命的悬空指针（Dangling Pointer）与未定义行为（Undefined Behavior）？

### 思考题 2：`bytesPerRow` (内存跨度 Padding) 的物理原因
在处理 `CVPixelBuffer` 时，为什么 `bytesPerRow`（每行字节数）往往**大于** `width * bytes_per_pixel`？
* 结合 Day 45 的知识：解释为什么 iOS 系统会在图像每行末尾自动补齐 Padding 到 64 字节的整倍数？

---

> [!TIP]
> **本节小结**：
> 掌握 **Swift `UnsafeRawPointer` 作用域闭包** 语法，并在 iOS 平台建立 **`didReceiveMemoryWarning` 低压显存换出** 机制，是保障端侧 AI 应用不被系统 OOM 强杀的定海神针。
