# Day 52: Android NDK 与原生 C++ 环境搭建

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，Android 应用程序的 UI 逻辑通常使用 Java / Kotlin 开发并运行在 Android Runtime (ART) 虚拟机中。但为了追求极致的 60 FPS 实时相机帧处理，神经网络推理必须通过 **Android NDK (Native Development Kit)** 下沉到纯 **C++ 语言**层执行。

今天我们将探究 JNI 跨语言调用原理，搭建标准的 `CMakeLists.txt` 构建工程，并编写第一个 JNI 接口。

---

## 1. 为什么 Android AI 推理必须下沉到 NDK C++？

在 Android 平台上，直接在 Java 层跑推理或预处理是不可接受的：

```
Android Java / Kotlin 层 (ART 虚拟机):
[ 垃圾回收 GC 频繁卡顿 ] ---> [ 无法直接调用 ARM NEON SIMD 指令 ] ---> [ JNI 频繁内存拷贝 ]

Android NDK 原生 C++ 层 (Native Engine):
[ 直连物理 CPU / GPU ] ---> [ 满载 ARM NEON 矢量加速 ] ---> [ 零 GC, 毫秒级流式响应 ]
```

### 核心收益：
1. **摆脱 ART 虚拟机 GC 卡顿**：Java/Kotlin 频繁创建 byte 数组会触发频繁的垃圾回收（Garbage Collection），引发严重的掉帧（Jitter）。
2. **硬件指令直接下发**：ARM NEON SIMD 矢量指令与 OpenMP 多线程仅能通过 C++ 原生代码编译并下发给 CPU。
3. **引擎兼容性**：MNN、NCNN、llama.cpp、OpenCV 的底层核心均使用纯 C++ 编写。

---

## 2. CMakeLists.txt 交叉编译工程配置

在 Android Studio 工程中，我们使用 **CMake** 来管理 C++ 代码的编译以及静态库/动态库（`.a` / `.so`）的链接。

一份标准的 MNN / NCNN Android CMake 配置文件如下：

```cmake
cmake_minimum_required(VERSION 3.18.1)
project("edge_yolo_native")

# 1. 开启 C++ 17 标准与 C++ 异常
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2. 设置第三方推理引擎 (如 NCNN / MNN) 的头文件与库路径
set(NCNN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/main/cpp/ncnn-android-vulkan/${ANDROID_ABI})
include_directories(${NCNN_DIR}/include/ncnn)

# 3. 引入预编译静态库 libncnn.a
add_library(ncnn STATIC IMPORTED)
set_target_properties(ncnn PROPERTIES IMPORTED_LOCATION ${NCNN_DIR}/lib/libncnn.a)

# 4. 引入 Android 系统原生日志库 log
find_library(log-lib log)

# 5. 编译我们自己的 Native JNI 共享库 libyolo_native.so
add_library(
    yolo_native
    SHARED
    src/main/cpp/native_bridge.cpp
    src/main/cpp/yolo_detector.cpp
)

# 6. 链接所有依赖库 (包括 OpenMP 并行库)
target_link_libraries(
    yolo_native
    ncnn
    ${log-lib}
    android
)
```

---

## 3. JNI (Java Native Interface) 跨语言调用机制

JNI 是 Java / Kotlin 与 C++ Native 层通信的桥梁。

### JNI 函数命名规范：
C++ 函数名称必须严格遵循格式：`Java_<包名>_<类名>_<方法名>`（包名中的 `.` 替换为 `_`）。

```
Java 包名: com.example.edge.yolo
类名    : NativeBridge
方法名  : initDetector
   │
   ▼
C++ 函数名: Java_com_example_edge_yolo_NativeBridge_initDetector
```

```mermaid
graph LR
    JavaUI["Android App (Kotlin / Java)<br/>CameraX 获取图像帧"] --> JNI_Call["JNI 接口调用<br/>NativeBridge.detectFrame()"]
    JNI_Call --> NativeCPP["C++ Native 共享库 (libyolo_native.so)"]
    NativeCPP --> EngineInference["NCNN / MNN 引擎前处理 & 推理"]
    EngineInference --> DrawBox["将坏点 Bounding Box 结果传回 Java/Canvas 绘制"]
```

---

## 4. 实战演练：手写完整的 JNI 接口与构建配置

我们编写 Python 代码仿真演示一个典型的 Android Native JNI C++ 头文件与 C++ 实现代码。

```python
# 仿真生成 Android NDK JNI 接口的头文件与 C++ 实现内容

jni_header_code = """// native_bridge.h - 自动生成的 JNI 对应头文件
#ifndef NATIVE_BRIDGE_H
#define NATIVE_BRIDGE_H

#include <jni.h>
#include <android/log.h>

#define LOG_TAG "AI_EDGE_NATIVE"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Class:     com_example_edge_yolo_NativeBridge
 * Method:    initDetector
 * Signature: (Ljava/lang/String;Ljava/lang/String;)Z
 */
JNIEXPORT jboolean JNICALL Java_com_example_edge_yolo_NativeBridge_initDetector
  (JNIEnv *env, jobject thiz, jstring param_path, jstring bin_path);

/*
 * Class:     com_example_edge_yolo_NativeBridge
 * Method:    detectFrame
 * Signature: ([BII)[F
 */
JNIEXPORT jfloatArray JNICALL Java_com_example_edge_yolo_NativeBridge_detectFrame
  (JNIEnv *env, jobject thiz, jbyteArray yuv_frame, jint width, jint height);

#ifdef __cplusplus
}
#endif
#endif
"""

jni_cpp_code = """// native_bridge.cpp - Native C++ JNI 实现代码
#include "native_bridge.h"
#include <vector>

JNIEXPORT jboolean JNICALL Java_com_example_edge_yolo_NativeBridge_initDetector
  (JNIEnv *env, jobject thiz, jstring param_path, jstring bin_path) {
  
  // 1. 将 Java String 转换为 C++ char*
  const char *c_param_path = env->GetStringUTFChars(param_path, nullptr);
  const char *c_bin_path = env->GetStringUTFChars(bin_path, nullptr);
  
  LOGI("正在初始化 Native YOLO 检测器, Param: %s", c_param_path);
  
  // ... 预留 MNN / NCNN 引擎初始化逻辑 ...
  bool init_success = true;
  
  // 2. 释放字符串句柄，防止内存泄露
  env->ReleaseStringUTFChars(param_path, c_param_path);
  env->ReleaseStringUTFChars(bin_path, c_bin_path);
  
  return init_success ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jfloatArray JNICALL Java_com_example_edge_yolo_NativeBridge_detectFrame
  (JNIEnv *env, jobject thiz, jbyteArray yuv_frame, jint width, jint height) {
  
  LOGI("接收到相机流帧 [Width:%d, Height:%d]", width, height);
  
  // 模拟返回检测结果: [x1, y1, x2, y2, score, label_id]
  std::vector<float> results = {100.0f, 150.0f, 300.0f, 400.0f, 0.95f, 1.0f};
  
  jfloatArray output_array = env->NewFloatArray(results.size());
  env->SetFloatArrayRegion(output_array, 0, results.size(), results.data());
  return output_array;
}
"""

if __name__ == "__main__":
    print("=== Android NDK JNI 接口代码生成成功 ===")
    print("1. [native_bridge.h] 代码预览:")
    print(jni_header_code[:350] + "\n...\n")
    print("2. [native_bridge.cpp] 代码预览:")
    print(jni_cpp_code[:400] + "\n...\n")
```

---

## 5. 思考与课后练习

### 思考题 1：NDK 中的 ABI 过滤与包体积控制
在 Android `build.gradle` 中设置 `ndk { abiFilters "arm64-v8a" }`：
* **思考**：为什么现代智能手机部署 AI 应用时，可以完全抛弃 32 位的 `armeabi-v7a`？只打包 64 位 `arm64-v8a` 能为 APK 节省多大体积？

### 思考题 2：JNI 句柄泄露 (Local Reference Leak)
如果在相机的每一帧回调中（每秒 30~60 次），JNI 函数内部创建了 `env->NewFloatArray()` 但没有及时释放或返回：
* 分析由此引发的 `JNI Local Reference Table Overflow` 崩溃原因。

---

> [!TIP]
> **本节小结**：
> 搭建 Android NDK + CMake 工程，并掌握 JNI 接口范式与内存释放规则，是将 NCNN / MNN 接入 Android 相机流的基本功。
