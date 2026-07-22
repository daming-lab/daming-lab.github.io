# Day 55: NPU 加速：iOS CoreML 基础

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，对于苹果 iOS / macOS 平台，除了使用 C++ 引擎（如 MNN / NCNN）外，苹果官方提供了极其强大的机器学习引擎——**CoreML**。CoreML 最大的物理优势在于它能直接无缝调度 Apple 芯片内置的物理 NPU 硬件：**ANE (Apple Neural Engine)**。

今天我们将探究 ANE 的硬件加速特性、使用 Python `coremltools` 将 PyTorch / ONNX 模型转换为 `.mlpackage`，并掌握 Swift 端的调用逻辑。

---

## 1. Apple Neural Engine (ANE) 与 CoreML 架构

苹果从 A11 Bionic 芯片开始在 iPhone 中引入了物理 NPU（Apple Neural Engine，目前 A17 Pro / M4 芯片上的 ANE 算子能力已达 38 TOPS）：

```mermaid
graph TD
    SwiftApp["1. iOS Swift App / Vision 框架"] --> CoreMLEngine["2. CoreML 框架 (CoreML.framework)<br/>根据性能与功耗自动调度子图"]
    CoreMLEngine --> ComputeUnits{"3. 自动计算单元分配 (ComputeUnits)"}

    ComputeUnits -- CPU --> CPU_Acc["Apple CPU (Accelerate / vDSP)"]
    ComputeUnits -- GPU --> GPU_MPS["Apple GPU (Metal Performance Shaders)"]
    ComputeUnits -- ANE --> ANE_Hardware["Apple Neural Engine (ANE)<br/>(高吞吐, 极致省电!)"]
```

### 1.1 CoreML 的三大多维收益

1. **极致省电与低发热**：运行在 ANE 硬件上时，功耗仅为 GPU 的 1/10，能有效防止手机因过热降频导致 60 FPS 相机流下滑。
2. **零拷贝系统整合**：与 iOS `AVFoundation` 相机流及 `Vision` 图像处理框架天然集成，支持 `CVPixelBuffer` 零拷贝传入。
3. **安全隐私**：全量计算 100% 发生在设备本地。

---

## 2. 模型转换工具链：`coremltools`

苹果提供了 Python 工具 `coremltools`，支持直接将 PyTorch 模型 (`torch.jit.trace`) 或 ONNX 模型转换为 iOS 原生 `.mlpackage` 包：

```python
import coremltools as ct
import torch

# 1. 转换 PyTorch Trace 模型
traced_model = torch.jit.trace(pytorch_model, dummy_input)

# 2. 调用 coremltools 转换为 CoreML 格式
coreml_model = ct.convert(
    traced_model,
    inputs=[ct.TensorType(name="input_image", shape=dummy_input.shape)],
    minimum_deployment_target=ct.target.iOS16
)

# 3. 保存为 .mlpackage 资产
coreml_model.save("YOLOv8_Nano.mlpackage")
```

### 2.1 强制指定计算单元 (Compute Units)

在转换或 Swift 初始化模型时，可以显式控制硬件调度策略：

```swift
let config = MLModelConfiguration()
// 选项 1: 允许所有计算单元 (CPU, GPU, ANE) 自动分配
config.computeUnits = .all

// 选项 2: 仅允许 CPU 和 ANE (绝对省电模式，禁止使用 GPU)
config.computeUnits = .cpuAndNeuralEngine
```

---

## 3. 怎样的算子能够 100% 运行在 ANE 上？

并非所有模型算子都能被 ANE 接收。如果模型中包含了 unsupported 算子，CoreML 会自动将其回退到 GPU 或 CPU 执行。

### ANE 友好型算子 (ANE-Friendly):
- `Conv2D`（尤其是 $1 \times 1, 3 \times 3$ 卷积）
- `Linear / GEMM` 矩阵乘法
- `LayerNorm`, `GroupNorm`, `BatchNorm`
- `Elementwise` 加乘、`ReLU`, `SiLU`, `GELU`

### 导致退化回 CPU 的算子:
- 包含复杂的动态 Python 循环逻辑。
- 频繁的 Tensor 重塑（如复杂的非连续 Slice / Gather）。

---

## 4. 实战演练：`coremltools` 转换策略仿真

我们用 Python 仿真写一个模拟 `coremltools` 将模型打包转换并设置 Image 预处理 Input 属性的脚本。

```python
class CoreMLConverterSimulator:
    """ 模拟 coremltools 转换与打包流程 """
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.inputs = []
        self.outputs = []
        self.target_ios = "iOS 16"

    def set_image_input(self, name: str, shape: tuple, scale: float = 1/255.0, bias: tuple = (0,0,0)):
        """ 将输入 Tensor 声明为 CVPixelBuffer Image 类型 (支持硬件预处理归一化) """
        self.inputs.append({
            "name": name,
            "type": "Image (CVPixelBuffer)",
            "shape": shape,
            "scale": scale,
            "bias": bias
        })
        print(f"  [CoreML Converter] 设定图像输入 [{name}]: Shape={shape}, Scale={scale:.4f}")

    def convert_and_save(self, save_path: str):
        print(f"\n[coremltools]: 开始解析 PyTorch / ONNX 模型为 ANE 优化结构...")
        print("  -> 正在融合 Conv + BatchNorm 算子...")
        print("  -> 正在匹配 ANE (Apple Neural Engine) 硬件算子库...")
        print(f"[coremltools]: 成功导出 CoreML 包: {save_path}")

if __name__ == "__main__":
    print("=== iOS CoreML 模型转换与 ANE 加速配置仿真 ===")
    converter = CoreMLConverterSimulator("YOLOv8_Car_Defect")
    
    # 设定图像输入，在 CoreML 内部自动完成 1/255 归一化
    converter.set_image_input("image_frame", shape=(1, 3, 640, 640), scale=0.00392157)
    converter.convert_and_save("YOLOv8_Car_Defect.mlpackage")
```

---

## 5. 思考与课后练习

### 思考题 1：CoreML 图像硬件预处理
在 `coremltools` 中，我们可以直接将输入类型指定为 `ct.ImageType`，并传入 `scale` 与 `bias`。
* **思考**：这样设置后，在 Swift 传入 `CVPixelBuffer` 时，归一化与 RGB 转换是在 CPU 上算的，还是在 ANE/GPU 硬件管线上零开销自动算完的？

### 思考题 2：CoreML 与 MNN / NCNN 在 iOS 上的选型
在 iOS App 开发中：
* 如果是一个标准的 YOLO 图像检测模型，为什么优先选 CoreML / ANE？
* 如果是一个魔改了自定义 C++ 算子的 LLM 引擎，为什么只能选 MNN / llama.cpp？

---

> [!NOTE]
> **本节小结**：
> 掌握 **CoreML 与 `coremltools` 转换**，并利用 **ANE (Apple Neural Engine)** 的极致能效比，是 iOS AI 应用实现低功耗、低发热、60 FPS 实时推断的王牌方案。
