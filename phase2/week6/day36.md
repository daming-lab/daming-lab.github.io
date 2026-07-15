# Day 36: MNN/NCNN 核心架构设计

## 今日目标
理解端侧推理框架的模块化设计思想。

## 详细任务

### 1. 核心流程拆解 (45 min)
- **三个阶段**：模型转换 (Convert) -> 模型加载 (Load) -> 推理执行 (Forward)。
- **任务**：阅读 MNN 或 NCNN 仓库的 README 和其官方架构图。

### 2. 前端与后端的解耦 (45 min)
- **前端 (Frontend)**：处理计算图，不涉及具体硬件指令。
- **后端 (Backend)**：针对 CPU, GPU (Vulkan/Metal), NPU (CoreML) 的具体加速实现。
- **任务**：在源码中寻找 `Backend` 文件夹，观察其包含的不同驱动实现。

### 3. 实战练习 (60 min)
- **任务**：分析 MNN 的 `Interpreter` 类。
    - 方法：`createSession`。
    - 方法：`runSession`。
- **思考**：为什么不直接在一次函数调用里搞定所有事情，而要引入 Session 概念？（提示：预优化）。

## 推荐阅读
- [MNN 官方资料库](https://www.yuque.com/mnn/en/introduction)

---
> [!NOTE]
> 记录下你的架构心得。一个好的推理引擎首先是一个优秀的分布式调度框架，然后才是一个算法库。
