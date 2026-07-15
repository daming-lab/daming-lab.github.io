# Day 66: 实战：让 AI 控制手机原生硬件

## 今日目标
打通“端侧 AI -> C++ -> OS API -> Hardware”的全链路。

## 详细任务

### 1. 硬件权限管理 (45 min)
- **任务**：在 Android Manifest / iOS Info.plist 配置相机与传感器权限。
- **异步回调**：理解为什么硬件调用必须是非阻塞的（避免 UI 假死）。

### 2. Native API 封装 (60 min)
- **任务**：实现一个简单的 C++ 硬件调用层。
    - 方法：`switch_camera_torch(bool on)`。
    - Android 侧通过 JNI 回调 Java `CameraManager`。
    - iOS 侧通过 Object-C++ 调用 `AVFoundation`。

### 3. 实战练习 (60 min)
- **任务**：
    - 将 Day 65 的 Function Calling 指令与本节的硬件接口挂钩。
    - 在手机上进行口令测试：“太黑了，帮我开下灯”。
    - 记录端到端（从你说完话到灯亮）的延迟。

---
> [!NOTE]
> 记录下端到端的响应时间。通过本地模型控制硬件，往往比通过云端模型快 2 倍以上，且无需网络。
