# Day 71: Android Systrace 与性能打点分析

## 今日目标
学会用“上帝视角”观察端侧 AI 在系统流水线中的位置。

## 详细任务

### 1. Systrace / Perfetto 配置 (45 min)
- **任务**：打开 Android 设备开发者选项，启用系统跟踪。
- **打点设置**：在你的 C++ 桥接代码中加入 `ATRACE_BEGIN` / `ATRACE_END`。

### 2. 瓶颈识别 (45 min)
- **任务**：运行一次推理。
- **分析报告**：观察渲染线程 (UI Thread) 是否被推理线程阻塞？
- **发现**：是否存在 GPU 任务返回延迟带来的 CPU 等待空转？

### 3. 实战练习 (60 min)
- **任务**：
    - 运行一阶段 Prefill 的 Systrace。
    - 记录下模型加载、算子初始化、模型运行三个阶段在 Timeline 上的占比。
    - 寻找其中耗时超过 100ms 的异常长算子节点。

---
> [!IMPORTANT]
> 记录下你的 Timeline 图。专业开发者不凭“感觉”调优，只凭 Systrace 上的毫秒数值说话。
