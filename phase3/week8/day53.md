# Day 53: iOS Xcode 与 C++ 桥接环境搭建

## 今日目标
掌握 iOS 平台下 Objective-C++/Swift 与 C++ 推理引擎的混合编程。

## 详细任务

### 1. Objective-C++ (.mm) 桥接 (45 min)
- **原理**：理解 `.mm` 扩展名如何让 C++ 代码直接在 iOS 项目中编译。
- **任务**：在 Xcode 中创建一个测试类，包含 `<iostream>`。

### 2. Static Library 引入 (45 min)
- **任务**：配置 `Search Paths`。
    - 导入 MNN 的 `framework` 或 `.a` 静态库。
    - 确保 `Bitcode` 与 `Architecture` 设置正确。

### 3. 实战练习 (60 min)
- **任务**：一个简单的真机 Demo。
    - 在 Swift 代码中调用 C++ 桥接层。
    - 在应用启动时打印模型加载成功的日志。
- **挑战**：理解 iOS 的 `Sandbox` 机制，如何正确读取存储在 App Bundle 里的模型文件？

---
> [!TIP]
> 记录下 Xcode 的配置坑点。相比 Android，iOS 的静态库依赖管理通常更为严格。
