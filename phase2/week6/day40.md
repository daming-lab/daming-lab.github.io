# Day 40: 调度器 (Scheduler) 与后端抽象执行

## 今日目标
理解如何让一份模型代码横跨 CPU, GPU, NPU 执行。

## 详细任务

### 1. 调度器 (Scheduler) (45 min)
- **作用**：遍历计算图，为每个算子在具体的 Backend（如 Metal, Vulkan）中选择最快的内核补丁。
- **任务**：阅读 NCNN 的 `Pipeline` 执行逻辑。

### 2. 算子库 (Op Libs) (45 min)
- **任务**：理解一个算子（如 Convolution）如何在不同设备上有不同的底层实现。
- **对比**：CPU 版 (C++) vs GPU 版 (OpenCL Shader)。

### 3. 实战练习 (60 min)
- **任务**：设计一个简化的 `Backend` 类。
    - 实现 `add_tensor(A, B)`。
    - 为 `CPUBackend` 实现其逻辑。
    - 为 `MockGPUBackend` 模拟异步调用的逻辑。
- **思考**：由同步转向异步执行时，如何保证计算结果的可见性（Sync Point）？

---
> [!NOTE]
> 记录下你对“硬件抽象层”的理解。这是作为一个高级端侧 AI 工程师必须掌握的大型项目架构能力。
