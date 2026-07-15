# Day 52: Android NDK 与原生 C++ 环境搭建

## 今日目标
理解 Android 如何调用 C++ 代码执行推理引擎。

## 详细任务

### 1. NDK 核心概念 (45 min)
- **Toolchain**：理解 `AArch64` 交叉编译器的作用。
- **任务**：下载 NDK 并在命令行验证 `ndk-build` 或 `cmake` 能够找到 Android 路径。

### 2. CMakeLists.txt 编写 (45 min)
- **任务**：编写一个简单的 `CMakeLists.txt`。
    - 引入 MNN 的预编译静态库 (`.a`) 或动态库 (`.so`)。
    - 链接 `liblog` (用于在 Android Logcat 中打印日志)。

### 3. 实战练习 (60 min)
- **任务**：创建第一个原生项目。
    - 实现一个 `main.cpp`。
    - 使用 MNN 的 API 打印出 MNN 的版本号。
    - 使用 `adb` 将编译好的二进制产物推送到手机 `/data/local/tmp` 运行。
- **收获**：掌握 `adb shell` 上的命令行调试技巧。

---
> [!IMPORTANT]
> 记录下你的 `adb shell` 运行结果。在端侧开发中，很多性能分析是直接在 `shell` 下完成的，而不是在 App 中。
