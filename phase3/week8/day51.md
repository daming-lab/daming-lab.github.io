# Day 51: MNN/NCNN 转换器使用与策略

## 今日目标
将 ONNX 模型转化为端侧引擎可执行的专有格式。

## 详细任务

### 1. 转换器参数解析 (45 min)
- **MNNConvert**：
    - `--fp16` 开关。
    - `--bizCode` 标识。
- **ncnn2mem**：理解为什么 NCNN 常常将参数与权重分为 `.param` 和 `.bin` 两个文件。

### 2. 量化转换策略 (45 min)
- **任务**：尝试在转换时指定 `--weightQuant`。
- **实验**：对比转换后的模型文件大小，验证其压缩比。

### 3. 实战练习 (60 min)
- **任务**：全链路尝试。
    - 将一个 Vision Transformer (ViT) 导出 -> ONNX -> MNN 格式。
    - 利用 `MNNV2` 的 `check.py` 验证转换后的输出结果是否与 PyTorch 原始结果一致。
- **深度排查**：如果误差变大，是量化导致还是算子实现不一致导致？

## 推荐阅读
- [MNN Model Convert Guide](https://www.yuque.com/mnn/en/model_convert)

---
> [!IMPORTANT]
> 记录下每一次转换的日志。转换器的报错往往是端侧开发者遇到的第一个拦路虎，学会看懂其 C++ 堆栈。
