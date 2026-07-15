# Day 54: NPU 加速：Android NNAPI 基础

## 今日目标
了解如何调用 Android 系统的 NPU 加速接口。

## 详细任务

### 1. NNAPI 原理 (45 min)
- **角色**：NNAPI 是一个抽象层，向下对接高通、联发科等厂商的 NPU 驱动。
- **限制**：并不是所有算子都受 NNAPI 支持（不支持的会降级到 CPU）。

### 2. MNN/TFLite 接入 NNAPI (45 min)
- **配置**：在 MNN 中设置 `MNN_FORWARD_NNAPI` 的会话配置。
- **任务**：阅读 MNN 如何通过 `Delegate` 模式将子图委派给系统的 NPU。

### 3. 实战练习 (60 min)
- **任务**：
    - 在真机（需 Android 8.1+）上启用 NNAPI 选项。
    - 运行一个包含 Conv2D 的简单模型。
    - 观察 `logcat`，确认任务是否真的被调度到了 NPU 后端。

## 推荐阅读
- [Android NNAPI Overview](https://developer.android.com/ndk/guides/neuralnetworks)

---
> [!IMPORTANT]
> 记录下 NPU 开启后的功耗与耗时变化。你会发现 NPU 虽然延迟不一定比 CPU 低，但其能效比（Perf/Watt）极高。
