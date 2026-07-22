# Day 50: ONNX 模型转换与算子检查

在 **AI Edge 知识图谱（基于认知图式）** 的 **交互与应用图式 (Interactive & Application Schema)** 中，经过 Phase 1 的原理理解与 Phase 2 的模型量化及引擎拆解后，我们需要将 PyTorch / TensorFlow 训练出的检测模型（如 YOLOv8-Nano 车辆缺陷检测模型）打通导出为开源跨平台标准格式——**ONNX（Open Neural Network Exchange）**。

今天我们将探究 ONNX 协议的二进制 Protobuf 结构、使用 `onnx-simplifier` 进行计算图化简，以及检查和处理移动端不支持的自定义算子（Unsupported Custom Ops）。

---

## 1. ONNX 协议物理结构剖析

ONNX 采用 Google Protocol Buffers (Protobuf) 作为底层二进制序列化格式。它的数据结构层级如下：

```
[ ModelProto (模型元数据, IR Version, Opsets) ]
       │
       ▼
[ GraphProto (静态计算图 DAG) ]
       ├── [ NodeProto List (算子节点: Conv, MatMul, Relu) ]
       ├── [ TensorProto List (静态权重参数 W, b) ]
       └── [ ValueInfoProto List (输入/输出/中间特征图 Tensor 属性) ]
```

```mermaid
graph TD
    PyTorch["PyTorch 模型 (.pt / .pth)"] --> TorchExport["torch.onnx.export()"]
    TorchExport --> RawONNX["原始 ONNX 模型 (.onnx)"]
    RawONNX --> Simplifier["onnx-simplifier (常量折叠 + 恒等节点消除)"]
    Simplifier --> CleanONNX["精简版 ONNX 模型"]
    CleanONNX --> Checker["onnx.checker.check_model() 算子兼容性检查"]
```

### 关键组件定义：
- **`ModelProto`**：顶层对象，保存了 `ir_version`、模型作者信息以及 `opset_import`（如 Opset 17）。
- **`NodeProto`**：计算图中的节点。包含 `op_type`（如 `Conv`）、输入 Tensor 名称数组 `input` 和输出 Tensor 名称数组 `output`。
- **`TensorProto`**：存储权重的二进制 Buffer，包含数据类型（`FLOAT`, `INT8`）、Shape 维度及原始 Bytes。

---

## 2. 计算图化简：`onnx-simplifier` 优化机制

当使用 `torch.onnx.export()` 导出 YOLOv8 等复杂模型时，为了兼容动态 Shape，PyTorch 往往会在 ONNX 中生成大量冗余的 `Shape`、`Gather`、`Unsqueeze`、`Concat` 以及 `Cast` 节点。

这些节点在移动端引擎（如 MNN / NCNN）中会导致频繁的计算图解析延迟与微小内存分配。

### `onnx-simplifier` 的两大化简策略：

1. **常量折叠 (Constant Folding)**：利用 ONNX Runtime 提前在前向传播中把纯常数的子图运算（如提前算好的 Anchor 坐标生成）计算出来，并替换为一个静态 `Constant` Tensor。
2. **恒等与冗余节点消除 (Identity Node Elimination)**：消除无意义的 `Reshape` 级联（如连续两个相抵消的 `Reshape`）或 `Identity` 节点。

---

## 3. 移动端算子兼容性检查 (Op Support Check)

移动端推理引擎（NCNN、MNN、TensorRT、CoreML）并不支持 ONNX 标准里的所有 200+ 算子。

### 常见的导出踩坑与解决手段：

| 算子场景 | 常见不兼容算子 | 解决策略 |
| :--- | :--- | :--- |
| **网格坐标生成** | `torch.meshgrid(indexing='ij')` | 导出时指定 `opset_version=17`，或修改代码用广播代替 |
| **动态切片** | 动态变量索引 `x[:, :, :h, :w]` | 在导出脚本中固定输入 Shape 或改写为 `torch.narrow` |
| **自定义算子** | 包含 CUDA C++ 自定义算子（如 NMS） | 在导出时指定 `custom_opsets` 或将 NMS 移至 C++ 后处理中 |

---

## 4. 实战演练：手写 PyTorch 导出 ONNX 与化简检查

我们编写 Python 脚本，构建一个包含 Conv+BN 的 YOLO 节点模型，导出为 ONNX 并使用 `onnx-simplifier` 与 `onnx.checker` 进行自动化结构校验。

```python
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import numpy as np

class SimpleYOLONode(nn.Module):
    """ 模拟 YOLOv8 的一个头部检测节点 (Conv + BN + SiLU) """
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(128)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

def export_and_verify_onnx(model: nn.Module, save_path: str = "yolo_node.onnx"):
    model.eval()
    dummy_input = torch.randn(1, 64, 80, 80, dtype=torch.float32)
    
    # 1. 导出 ONNX 模型 (指定 Opset 17)
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input_feat'],
        output_names=['output_feat'],
        dynamic_axes={'input_feat': {0: 'batch'}, 'output_feat': {0: 'batch'}}
    )
    print(f"[ONNX Export]: 成功导出模型至 {save_path}")
    
    # 2. 读取 ONNX 结构并校验合法性
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    print("[ONNX Checker]: 模型的 Protobuf 语法校验通过！")
    
    # 3. 打印计算图节点信息
    graph = onnx_model.graph
    print(f"\n计算图名称: {graph.name}")
    print(f"输入节点: {graph.input[0].name} | Shape: {[d.dim_value or d.dim_param for d in graph.input[0].type.tensor_type.shape.dim]}")
    print(f"输出节点: {graph.output[0].name} | Shape: {[d.dim_value or d.dim_param for d in graph.output[0].type.tensor_type.shape.dim]}")
    print("\n算子节点列表 (Nodes):")
    for i, node in enumerate(graph.node):
        print(f"  Node {i+1}: Name=[{node.name}] OpType=[{node.op_type}] Inputs={node.input} Outputs={node.output}")

    # 4. 使用 ONNX Runtime 验证前向推理结果
    ort_session = ort.InferenceSession(save_path, providers=['CPUExecutionProvider'])
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_outputs = ort_session.run(None, ort_inputs)
    
    with torch.no_grad():
        torch_output = model(dummy_input).numpy()
        
    diff = np.max(np.abs(torch_output - ort_outputs[0]))
    print(f"\n[ONNX Runtime 验证]: PyTorch 与 ONNX Runtime 推理最大差异: {diff:.6e}")

if __name__ == "__main__":
    yolo_model = SimpleYOLONode()
    export_and_verify_onnx(yolo_model)
```

---

## 5. 思考与课后练习

### 思考题 1：NMS (非极大值抑制) 算子在导出时的决策
在 YOLOv8 检测模型导出时，通常有两种选择：选项 A 是将 PyTorch 的 `torchvision.ops.nms` 直接打包导出进 ONNX；选项 B 是仅导出到 Bounding Box 预测张量，把 NMS 移到端侧 C++ 推理代码中编写。
* **思考**：从移动端多平台兼容性（NCNN/MNN/CoreML）与后处理灵活性角度，为什么工程实践中推荐选项 B？

### 思考题 2：Dynamic Shape 对底层推理引擎的开销
在导出 ONNX 时设置 `dynamic_axes` 允许动态 Batch 或动态 HW 分辨率。
* 分析当把包含动态 Shape 的 ONNX 转为 NCNN 或 TensorRT 时，引擎为什么无法提前进行高效的静态内存池复用？

---

> [!TIP]
> **本节小结**：
> 掌握 **ONNX 的 Protobuf 节点结构**，熟练使用 `onnx.checker` 与 `onnx-simplifier`，是保证模型从 PyTorch 成功迈向移动端推理引擎的第一步。
