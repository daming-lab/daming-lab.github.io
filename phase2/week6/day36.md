# Day 36: MNN/NCNN 核心架构设计

在 **AI Edge 知识图谱（基于认知图式）** 的 **顺应与执行图式 (Accommodation & Execution Schema)** 中，经过 Phase 2 前两周（Week 4-5）的模型量化压缩后，我们将神经网络“同化”成了高效的 INT8 / INT4 算子。接下来，我们需要了解这些算子是如何在 **MNN（阿里开源）** 与 **NCNN（腾讯开源）** 等主流移动端推理引擎中被高效调度与执行的。

今天我们将剖析移动端推理引擎的前后端解耦架构、张量（Tensor/Mat）内存抽象以及最小引擎原型的实现。

---

## 1. 移动端推理引擎的解耦架构

一个优秀的移动端推理引擎（MNN / NCNN / TFLite）绝不是一坨乱七八糟的 C++ 代码，而是遵循了高度解耦的**前后端分离架构**：

```mermaid
graph TD
    subgraph FrontEnd["1. 前端解析层 (Front-end Parser)"]
        ModelFile["ONNX / TFLite / PyTorch 模型文件"] --> ModelParser["Model Loader & Parser<br/>(构建统一中间表示 IR)"]
        ModelParser --> GraphOpt["计算图优化 (Graph Optimizer)<br/>(算子融合、常量折叠)"]
    end

    subgraph CoreEngine["2. 核心调度层 (Core Engine & Scheduler)"]
        GraphOpt --> TopologySort["静态拓扑排序 (Topological Sort)"]
        TopologySort --> MemoryPlanner["内存复用规划器 (Memory Planner)"]
        MemoryPlanner --> TaskScheduler["硬件 Task 调度器 (Scheduler)"]
    end

    subgraph BackEnd["3. 硬件执行后端 (Hardware Backends)"]
        TaskScheduler --> CPU_Backend["CPU Backend (NEON SIMD / Assembly)"]
        TaskScheduler --> GPU_Backend["GPU Backend (OpenCL / Metal / Vulkan)"]
        TaskScheduler --> NPU_Backend["NPU Backend (NNAPI / CoreML)"]
    end
```

### 1.1 前端与后端的职责分工

1. **前端 (Front-end Parser)**：
   - 负责读取磁盘上的模型文件（如 ONNX、TFLite 或二进制 `.mnn` / `.param`）。
   - 将框架特定的 Operator（如 `onnx::Conv`）转化为引擎内部统一的 **Op 定义 (Internal IR)**。
   - 进行平台无关的**计算图优化（Graph Optimization）**。
2. **后端 (Back-end Pipeline)**：
   - 针对特定的物理硬件（如 ARM Cortex CPU, Adreno GPU, Apple Metal, NNAPI）。
   - 负责具体 Kernel 算子（如 NEON 版本的 GEMM、OpenCL Shader）的编译与指令下发。
   - 实现**硬件相关的物理内存分配与对齐**。

---

## 2. 核心张量抽象：Tensor vs Mat

在 NCNN 与 MNN 中，数据的物理承载对象有所区别：

- **NCNN `ncnn::Mat`**：专为图像处理与 CNN 打造，默认采用 **NCHW 或 Packed Channel** 内存布局，自带引用计数与内存自动释放。
- **MNN `MNN::Tensor`**：更加通用的多维张量，支持 **NC4HW4 / NC8HW8** 内存布局（针对 ARM NEON 的 4-way / 8-way SIMD 寄存器进行了专门的步长 Stride 填充对齐）。

### 2.1 NC4HW4 布局在 ARM NEON 上的优势

在传统 NCHW 布局中，对同一像素的 4 个 Channel 计算卷积时，数据在内存中是不连续的。
MNN 推出的 **NC4HW4** 布局将 Channel 维按 4 个一组切分打包：

$$\text{Shape: } [N, \lceil C/4 \rceil, H, W, 4]$$

使连续 4 个 Channel 的数据在内存中紧密相连，一次 `vld1q_f32` 指令即可装载全部 4 个通道的数据放入 128-bit NEON 寄存器！

---

## 3. 实战演练：手写一个迷你推理引擎架构原型

我们用 Python 面向对象的方式，模拟 MNN 前后端解耦与 Tensor 内存管理的底层类结构。

```python
import numpy as np
from typing import List, Dict

class Tensor:
    """ 模拟推理引擎底层 Tensor """
    def __init__(self, shape: tuple, name: str = ""):
        self.shape = shape
        self.name = name
        self.data = np.zeros(shape, dtype=np.float32)
        self.ref_count = 0 # 引用计数

class OpBase:
    """ 算子抽象基类 (Operator IR) """
    def __init__(self, name: str):
        self.name = name
        self.inputs: List[Tensor] = []
        self.outputs: List[Tensor] = []

    def forward(self):
        raise NotImplementedError

class Conv2DOp(OpBase):
    """ 模拟卷积算子 """
    def __init__(self, name: str, in_channels: int, out_channels: int):
        super().__init__(name)
        self.w = np.random.normal(0, 0.1, size=(out_channels, in_channels, 3, 3))

    def forward(self):
        # 简单模拟前向计算
        x = self.inputs[0].data
        b, c, h, w = x.shape
        out_c = self.w.shape[0]
        # 输出尺寸保持相同 (Padding=1)
        self.outputs[0].data = np.ones((b, out_c, h, w), dtype=np.float32) * 0.5
        print(f"  [Executing Op: {self.name}] Conv2D Input:{x.shape} -> Output:{self.outputs[0].data.shape}")

class SimpleEngineParser:
    """ 模拟引擎解析器与调度器 """
    def __init__(self):
        self.op_pipeline: List[OpBase] = []
        self.tensors: Dict[str, Tensor] = {}

    def build_dummy_network(self):
        """ 模拟解析模型构建网络图: Input -> Conv1 -> Conv2 -> Output """
        t_in = Tensor((1, 3, 224, 224), "input")
        t_mid = Tensor((1, 16, 224, 224), "mid_feat")
        t_out = Tensor((1, 32, 224, 224), "output")
        
        conv1 = Conv2DOp("conv1", 3, 16)
        conv1.inputs.append(t_in)
        conv1.outputs.append(t_mid)
        
        conv2 = Conv2DOp("conv2", 16, 32)
        conv2.inputs.append(t_mid)
        conv2.outputs.append(t_out)
        
        self.op_pipeline = [conv1, conv2]
        self.tensors = {"input": t_in, "mid_feat": t_mid, "output": t_out}

    def run(self, input_data: np.ndarray):
        """ 执行 Pipeline 推理 """
        self.tensors["input"].data = input_data
        print("=== 开始执行推理引擎 Pipeline ===")
        for op in self.op_pipeline:
            op.forward()
        print("=== 推理 Pipeline 执行完成 ===")
        return self.tensors["output"].data

if __name__ == "__main__":
    engine = SimpleEngineParser()
    engine.build_dummy_network()
    
    dummy_img = np.random.uniform(0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    output = engine.run(dummy_img)
    print(f"最终输出 Tensor Shape: {output.shape}")
```

---

## 4. 思考与课后练习

### 思考题 1：前端与后端的解耦边界
在 MNN 引擎中，假如有两个后端（`CPUBackend` 与 `MetalGPUBackend`），为什么算子的 Shape 推导（Shape Inference）应该放在通用前端进行，而算子的矩阵打包（Packing）必须在各自 Backend 内部进行？

### 思考题 2：NCNN 的纯 C++ 零依赖设计
NCNN 引擎在设计之初就明确决定“不依赖任何第三方库（如 Protobuf 或 OpenCV）”。
* 思考：这种零依赖设计对于移动端（iOS/Android）App 瘦身（Binary Size / APK 包体积）有什么决定性优势？

---

> [!TIP]
> **本节小结**：
> 移动端推理引擎的本质是**“跨平台的静态图执行器”**。理解前后端分离设计与 NC4HW4 等内存布局，是迈向引擎图优化与底层 NEON 优化的第一步。
