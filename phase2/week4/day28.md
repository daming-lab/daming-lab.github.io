# Day 28: 复盘：手写一个张量量化器类

## 今日目标
封装本周所得，构建你的第一个模型压缩工具。

## 详细任务

### 1. 类结构设计 (45 min)
- **任务**：实现 `class TensorQuantizer`。
    - 方法：`calibrate(data)`（计算 Scale 和 ZP）。
    - 方法：`quantize(data)`。
    - 方法：`dequantize(q_data)`。

### 2. 策略集成 (60 min)
- **功能点**：
    - 支持 Symmetric / Asymmetric 开关。
    - 支持基于 Max-min 或 KL 散度的校准模式。

### 3. 复盘练习 (60 min)
- **任务**：量化你 Week 2 的 Transformer Block 中的一个 Linear 层。
- **最终测试**：
    - 输入相同的数据。
    - 对比运行完量化后 Block 的 Output 与 FP32 原始 Block 的 Error。
- **记录**：记录下你认为量化最难掌握的三个点。

---
> [!NOTE]
> 祝贺完成 Phase 2 的第一周！下周我们将进入更前沿的 **AWQ/GPTQ** 领域，那是让百亿模型跑在手机上的真正的魔法。
