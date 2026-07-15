# Day 13: 组装你的第一个 Transformer Block

## 今日目标
将本周所有的零散组件组合成一个可工作的模型单元。

## 详细任务

### 1. 流程组装 (Graph Construction) (60 min)
- **子组件清单**：MHA -> Residual -> LayerNorm -> MLP -> Residual -> LayerNorm。
- **任务**：编写 `TransformerBlock` 类，实现 `forward` 逻辑。

### 2. 残差连接 (Residual) (45 min)
- **工程意义**：理解 $x + \text{SubLayer}(x)$ 为什么能解决深层网络的退化。
- **任务**：确保你的实现中加法两边的 Tensor 维度完全一致。

### 3. 实战练习 (60 min)
- **一次完整推理**：
    - 创建一个随机 Dummy 输入 `(Batch=1, Seq=16, Hidden=512)`。
    - 通过你的整个 Block。
    - 手动验证输出形状是否仍为 `(1, 16, 512)`。
    - 如果形状变了，排查你在 MHA 或 MLP 中的转置路径。

---
> [!IMPORTANT]
> 这是你通往 Transformer 大师的里程碑。在这个 Block 跑通之后，你离大模型只剩“堆叠堆数”了。
