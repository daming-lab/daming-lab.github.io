# Day 57: JNI 高效数据传递 (ByteBuffer)

在 **AI Edge 知识图谱（基于认知图式）** 的 **交互与应用图式 (Interactive & Application Schema)** 中，当我们需要将 Android 平台的实时相机图像帧（每秒 30~60 帧，单帧数 MB）传递给 C++ Native 推理引擎时，**数据拷贝是引发卡顿的第一杀手**。

今天我们将探究传统 JNI 数组拷贝的性能瓶颈，并掌握使用 **JNI DirectByteBuffer** 实现 Java 与 C++ 之间物理内存 **零拷贝（Zero-Copy）共享** 的核心技术。

---

## 1. 传统 JNI 拷贝 vs 零拷贝 (Zero-Copy)

在 Android 中，Java / Kotlin 对象的内存由 ART 虚拟机的垃圾回收器（GC）动态管理。

### 1.1 传统 JNI `jbyteArray` 拷贝痛点

```
Java 堆内存 (Managed Heap)                  C++ Native 内存 (Unmanaged)
[ CameraX 产生 byte[] ] --(JNI Memcpy 拷贝)--> [ C++ 临时数组 ] ---> [ 引擎推理 ]
                                                    │
                                                    ▼
                                            (需手动调用 Release 释放)
```
- **耗时与卡顿**：调用 `env->GetByteArrayElements()` 会强行引发一次从 JVM 堆到 Native 堆的全量 `memcpy`。在 1080P 相机流下，每秒产生约 $60 \times 3\text{ MB} = 180\text{ MB/s}$ 的拷贝垃圾，直接将 ART 虚拟机的 **GC 停顿（GC Pauses）** 顶满，导致相机画面严重掉帧卡顿。

---

### 1.2 JNI DirectByteBuffer 零拷贝原理

为了彻底消灭数据拷贝，Java NIO 引入了 **`DirectByteBuffer`（堆外直接内存）**：

$$\text{Java 对象 DirectByteBuffer} \iff \text{C++ 物理指针 } \texttt{void*} \quad (\textbf{共享同一块物理内存!})$$

```mermaid
graph LR
    CameraX["Android CameraX / ImageReader<br/>申请 DirectByteBuffer"] --> SharedMemory["堆外连续物理内存 (Off-heap DRAM)<br/>(0 字节拷贝!)"]
    SharedMemory --> NativeCPP["C++ Native 引擎<br/>env->GetDirectBufferAddress()"]
```

> [!TIP]
> **物理零拷贝收益**：
> C++ 通过 `GetDirectBufferAddress` 直接拿到物理内存首地址，**数据搬运耗时由几毫秒降低至 0 毫秒**！且不会在 JVM 堆内部产生任何垃圾对象，完全消除了 GC 停顿。

---

## 2. 核心 JNI API 与语法说明

### 2.1 Java / Kotlin 端创建 DirectByteBuffer

```kotlin
// 在 Android 端直接申请堆外内存
val bufferSize = 1920 * 1080 * 3 / 2 // YUV420 大小
val directBuffer: ByteBuffer = ByteBuffer.allocateDirect(bufferSize)
```

### 2.2 Native C++ 端提取物理指针

```cpp
JNIEXPORT void JNICALL Java_com_example_NativeBridge_processDirectFrame(
    JNIEnv *env, jobject thiz, jobject direct_buffer, jint width, jint height
) {
    // 1. 获取 DirectByteBuffer 的物理内存首地址 (零拷贝!)
    void *buffer_ptr = env->GetDirectBufferAddress(direct_buffer);
    
    if (buffer_ptr == nullptr) {
        LOGE("获取 DirectBuffer 地址失败!");
        return;
    }

    // 2. 强转为 uint8_t* 供 C++ 引擎直接读取
    uint8_t *yuv_bytes = static_cast<uint8_t*>(buffer_ptr);
    
    // ... 直接送入 MNN / NCNN 预处理与推理 ...
}
```

---

## 3. 实战演练：JNI 拷贝 vs 零拷贝耗时仿真测试

我们用 Python 模拟传统 JNI `memcpy` 与 `DirectByteBuffer` 零拷贝指针共享在 60 FPS 相机流下的传输性能差距。

```python
import numpy as np
import time

def simulate_traditional_jni_copy(java_array: np.ndarray) -> np.ndarray:
    """ 模拟传统 JNI GetByteArrayElements 的全量物理拷贝 """
    # 强制产生一次物理内存复制 (Memcpy)
    cpp_native_buffer = java_array.copy()
    return cpp_native_buffer

def simulate_direct_byte_buffer_zero_copy(java_direct_buffer: np.ndarray) -> np.ndarray:
    """ 模拟 JNI GetDirectBufferAddress 零拷贝指针共享 """
    # 仅获取内存视图 (View/Pointer), 零拷贝!
    cpp_native_ptr = java_direct_buffer
    return cpp_native_ptr

if __name__ == "__main__":
    np.random.seed(42)
    # 模拟 1080P 相机帧 60 FPS 下的数据量 (1920x1080 YUV420 = ~3.1 MB)
    frame_size = 1920 * 1080 * 3 // 2
    dummy_frame = np.random.randint(0, 256, size=(frame_size,), dtype=np.uint8)
    
    num_frames = 60 # 模拟 1 秒 60 帧
    
    # 1. 传统 JNI 拷贝测试
    t0 = time.perf_counter()
    for _ in range(num_frames):
        cpp_buf = simulate_traditional_jni_copy(dummy_frame)
    t1 = time.perf_counter()
    t_copy = (t1 - t0) * 1000
    
    # 2. DirectByteBuffer 零拷贝测试
    t0 = time.perf_counter()
    for _ in range(num_frames):
        cpp_ptr = simulate_direct_byte_buffer_zero_copy(dummy_frame)
    t1 = time.perf_counter()
    t_zero_copy = (t1 - t0) * 1000

    print("=== JNI 传统拷贝 vs DirectByteBuffer 零拷贝性能对比 ===")
    print(f"模拟场景: 60 FPS 1080P 相机帧 (单秒处理数据总量: {frame_size * 60 / (1024**2):.1f} MB)")
    print(f"1. 传统 JNI memcpy 拷贝总耗时 : {t_copy:.2f} ms")
    print(f"2. DirectByteBuffer 零拷贝耗时: {t_zero_copy:.2f} ms")
    print(f"传输加速比 (Speedup)           : {t_copy / t_zero_copy:.1f} x (消除了 100% 的拷贝开销与 GC 隐患!)")
```

---

## 4. 思考与课后练习

### 思考题 1：CameraX `ImageProxy` 的内存物理流向
在 Android CameraX 的 `imageAnalysis.setAnalyzer` 中，`imageProxy.planes[0].buffer` 恰好就是一个 `DirectByteBuffer`。
* **思考**：为什么从 CameraX 拿到 `buffer` 直接传给 C++ JNI，能达成从摄像头硬件 DMA 直通 C++ 引擎的“全链路零拷贝”？

### 思考题 2：DirectByteBuffer 的生命周期陷阱
在 C++ 端将 `GetDirectBufferAddress` 获取的指针存入全局静态变量中供后续异步线程使用：
* **悬空指针警告**：如果 Java 端的 `ImageProxy` 已经调用了 `.close()` 释放了这块 DirectBuffer，C++ 异步线程继续读取该指针会发生什么致命崩溃？

---

> [!IMPORTANT]
> **本节小结**：
> **`DirectByteBuffer` + `GetDirectBufferAddress`** 是 Android 端跨语言传输图像帧与张量数据的工业级标准。牢记“0 字节拷贝”原则，才能保证相机流推理达到流畅的 60 FPS。
