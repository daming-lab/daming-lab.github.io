# Day 51: MNN/NCNN 转换器使用与策略

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，完成 ONNX 模型的导出与简化后，下一个核心步骤就是利用转换工具（如 `mnnconvert` 与 `onnx2ncnn`）将其转换为能够在 Android / iOS 真机上加载的最终模型资产（`.mnn` 或 `.param / .bin`）。

今天我们将解析 **NCNN `.param` 文本文件** 与 **MNN `.mnn` 二进制文件** 的底层物理结构，并掌握模型转换失败时的诊断技巧。

---

## 1. 转换工具链与模型资产结构

不同的移动端推理引擎采用了不同的模型文件组织形式：

```mermaid
graph TD
    ONNX["ONNX 模型文件 (.onnx)"] --> ConverterChoice{"选择目标引擎转换器"}

    ConverterChoice -- mnnconvert --> MNN_File["MNN 格式: model.mnn<br/>(单二进制文件, 集成计算图与权重)"]

    ConverterChoice -- onnx2ncnn --> NCNN_Files["NCNN 格式: 双文件组合"]
    NCNN_Files --> ParamFile["1. model.param (纯文本文件)<br/>记录网络结构, 算子节点, 内存连接线"]
    NCNN_Files --> BinFile["2. model.bin (纯二进制文件)<br/>存储连续对齐的物理权重数据"]
```

---

## 2. NCNN `.param` 结构深度剖析

NCNN 采用了极具特色的纯文本 `.param` 描述文件。理解 `.param` 的语法，是进行模型调试与魔改的基础。

一个真实的 YOLOv8 `.param` 文件示例如下：

```text
7767517                     <-- 1. NCNN 魔数 / 版本标识符
15 17                       <-- 2. 图结构概览: [Layer 算子节点数] [Blob 内存连接线数]
Input            in0        0 1 in0
Conv             conv1      1 1 in0 out1 0=64 1=3 2=1 3=1 4=1 5=1 6=1728
ReLU             relu1      1 1 out1 out1 0=0.000000
Pooling          pool1      1 1 out1 out2 0=0 1=2 2=2 3=0 4=0
...
```

### 2.1 每一行的字段释义：

```text
[OpType]   [OpName]   [InputCount] [OutputCount] [InputBlobs...] [OutputBlobs...] [Key=Value Params...]
  Conv      conv1          1            1            in0            out1        0=64 1=3 2=1 ...
```

- **`OpType`**：NCNN 内置的算子类型（如 `Input`, `Conv`, `ReLU`, `Concat`, `Reshape`）。
- **`InputBlobs / OutputBlobs`**：张量数据线的名称（数据流连接线）。
- **`Key=Value Params`（算子超参数）**：
  - `0=64`：输出 Channel 数。
  - `1=3`：Kernel 尺寸 ($3 \times 3$)。
  - `2=1`：Dilation (膨胀系数)。
  - `3=1`：Stride (步长)。
  - `4=1`：Padding (填充)。
  - `6=1728`：权重数据的字节/元素总数（用于在 `.bin` 中对齐寻址）。

---

## 3. 转换常见报错与诊断策略 (Troubleshooting)

在将 YOLOv8 或自定义 PyTorch 模型转换为 MNN / NCNN 时，经常遇到报错：

### 报错一：`Unsupported Layer op_type: NonMaxSuppression`
- **产生原因**：模型中导出了 ONNX 原生的 NMS 节点，而 MNN / NCNN 的转换器并不支持将其自动转换为 C++ 内置算子。
- **解决策略**：使用 `onnx-simplifier` 将后处理剪切，仅将 Backbone 与 Head 部分转换为 `.param / .bin`，把 NMS 移至 C++ 层实现。

### 报错二：`Dimension Mismatch / Shape Infer Failed`
- **产生原因**：ONNX 模型中包含了动态 Shape（如 `0=-1`），导致转换器在推导中间通道时失败。
- **解决策略**：在转换命令中显示传递输入 Shape，如：
  ```bash
  # MNN 转换命令
  mnnconvert -f ONNX --modelFile yolo.onnx --MNNModel yolo.mnn --bizCode MNN
  
  # NCNN 优化压缩命令
  ncnnoptimize yolo.param yolo.bin yolo_opt.param yolo_opt.bin 0
  ```

---

## 4. 实战演练：手写 NCNN `.param` 文本解析器

我们用 Python 编写一个简易的 `NCNNParamParser`，读取并解析 NCNN 文本文件的节点结构与参数字典。

```python
import io

class NCNNParamParser:
    def __init__(self, param_content: str):
        self.content = param_content
        self.layers = []
        self.magic = 0
        self.layer_count = 0
        self.blob_count = 0

    def parse(self):
        lines = [line.strip() for line in self.content.strip().split('\n') if line.strip()]
        if not lines:
            raise ValueError("Empty param content")
            
        # 1. 第一行为 Magic
        self.magic = int(lines[0])
        # 2. 第二行为 layer_count blob_count
        counts = lines[1].split()
        self.layer_count = int(counts[0])
        self.blob_count = int(counts[1])
        
        # 3. 解析从第 3 行开始的 Layer 节点
        for line in lines[2:]:
            tokens = line.split()
            op_type = tokens[0]
            op_name = tokens[1]
            in_count = int(tokens[2])
            out_count = int(tokens[3])
            
            idx = 4
            inputs = tokens[idx : idx + in_count]
            idx += in_count
            outputs = tokens[idx : idx + out_count]
            idx += out_count
            
            # 解析 Key=Value 参数 (如 0=64 1=3)
            params = {}
            for param_str in tokens[idx:]:
                if '=' in param_str:
                    k, v = param_str.split('=')
                    params[int(k)] = v
                    
            self.layers.append({
                "op_type": op_type,
                "op_name": op_name,
                "inputs": inputs,
                "outputs": outputs,
                "params": params
            })

if __name__ == "__main__":
    dummy_param_text = """7767517
3 3
Input            in0        0 1 in0
Conv             conv1      1 1 in0 mid0 0=16 1=3 2=1 3=2 4=1 6=432
ReLU             relu1      1 1 mid0 out0 0=0.000000
"""
    parser = NCNNParamParser(dummy_param_text)
    parser.parse()
    
    print("=== NCNN .param 文件语法解析报告 ===")
    print(f"Magic Identifier: {parser.magic}")
    print(f"包含 Layer 算子数 : {parser.layer_count} | 包含 Blob 内存线数: {parser.blob_count}\n")
    print("节点解析明细:")
    for i, layer in enumerate(parser.layers):
        print(f" Layer {i+1}: [{layer['op_type']:10s}] Name:[{layer['op_name']:7s}] Inputs:{layer['inputs']} Outputs:{layer['outputs']} Params:{layer['params']}")
```

---

## 5. 思考与课后练习

### 思考题 1：NCNN 双文件加密防护
在商用 Android App 部署中，`.param` 文本文件可以直接用记事本打开，泄露了神经网络架构。
* **思考**：如何利用 `ncnn2mem` 工具将 `.param` 转换为加密编译进二进制可执行文件的 C++ 头文件代码（`yolo.id.h`）？

### 思考题 2：`ncnnoptimize` 静态量化与算子裁减
命令 `ncnnoptimize yolo.param yolo.bin opt.param opt.bin 0` 末尾的 `0` 代表 FP32/FP16 模式选择。
* 查询文档：将参数改为 `6`（即带 FP16 存储压缩）对模型体积和加载速度会产生什么影响？

---

> [!NOTE]
> **本节小结**：
> 掌握 NCNN `.param` 文本的字段结构与 MNN 的 `.mnn` 转换，是进行移动端模型资产打包、算子剪裁以及排除转换报错的关键基本功。
