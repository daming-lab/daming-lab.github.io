# Day 50: ONNX 模型转换与算子检查

## 今日目标
掌握模型从训练框架到部署框架的核心“中转站”。

## 详细任务

### 1. ONNX 导出 (45 min)
- **任务**：编写 Python 脚本。
    - 定义一个简单的 Transformer Block 或 CNN 模型。
    - 使用 `torch.onnx.export` 导出为 `.onnx`。
- **动态轴 (Dynamic Axes)**：设置 Seq Len 为动态，允许输入不同长度的文本。

### 2. 模型可视化 (30 min)
- **工具**：使用 [Netron](https://netron.app/) 查看模型拓扑图。
- **任务**：检查导出的模型中是否包含大量冗余的 `Shape` 或 `Gather` 算子。

### 3. 实战练习 (60 min)
- **任务**：算子对齐检查。
    - 下载一个开源模型。
    - 使用 `onnx.checker` 验证其合法性。
    - 运行 `onnxsim` (ONNX Simplifier) 进行图裁剪。
- **思考**：为什么 MNN/NCNN 不直接支持 PyTorch 的 `.pth` 格式？

## 推荐阅读
- [ONNX Documentation Official](https://onnx.ai/onnx/intro/)

---
> [!TIP]
> 记录下 `onnxsim` 优化前后的计算图差异。简化图结构是减少端侧初始化时间的关键。
