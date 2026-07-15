# Day 72: iOS Instruments：从 CPU 到 GPU 的全量监控

## 今日目标
掌握 Apple 官方最强大的性能调优利器。

## 详细任务

### 1. Time Profiler 采集 (45 min)
- **任务**：在真机上开启 `Instruments -> Time Profiler`。
- **堆栈分析**：找到 C++ 推理引擎中耗时最深的函数（如 `Convolution::forward`）。

### 2. GPU Driver & Metal 分析 (45 min)
- **任务**：使用 `Metal Toolset`。
    - 检查 GPU 带宽利用率。
    - 观察 ANE (Apple Neural Engine) 的实时负载情况。

### 3. 实战练习 (60 min)
- **任务**：
    - 采集一次长文本生成的 Performance Trace。
    - 识别出因为频繁进行显存数据交换 (Copyback) 导致的瓶颈。
    - 尝试通过减少 UI 刷新频率，观测推理 TPS 的微小提升。

---
> [!TIP]
> 记录下你的发现。在 iOS 平台上，Instrument 是判断你是否具备高级工程师素养的分水岭。
