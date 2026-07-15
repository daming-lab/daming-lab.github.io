# Day 55: NPU 加速：iOS CoreML 基础

## 今日目标
掌握 Apple 闭环生态下极致的 AI 加速方案。

## 详细任务

### 1. CoreML 模型格式 (45 min)
- **任务**：使用 `coremltools` 将 ONNX 转换为 `.mlpackage` 格式。
- **优势**：深度集成 Apple A 系列芯片的神经元引擎 (ANE)。

### 2. Inference Engine 调用 CoreML (45 min)
- **配置**：在 MNN 中设置 `MNN_FORWARD_COREML` 选项。
- **理解**：理解为什么 MNN 还要再次封装一层 CoreML（为了跨平台代码的统一性）。

### 3. 实战练习 (60 min)
- **任务**：
    - 在 iPhone 真机上运行推理。
    - 使用 Xcode 的 `Instruments` 工具观察 ANE 的活跃情况。
- **深度思考**：如果模型中包含 CoreML 不支持的自定义算子，系统会发生什么？（Fall back to GPU/CPU）。

---
> [!NOTE]
> 记录下 CoreML 开启后的对比数据。ANE 是目前端侧 AI 性能最稳健的硬件单元。
