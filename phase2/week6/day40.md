# Day 40: 调度器 (Scheduler) 与后端抽象执行

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，移动端 SoC（系统单芯片）包含极具差异化的异构硬件：**CPU（ARM NEON）**、**GPU（Qualcomm Adreno / ARM Mali / Apple Metal）** 以及 **NPU / DSP（Qualcomm Hexagon / Apple ANE）**。

今天我们将探究移动端推理引擎如何通过 **后端抽象层 (Backend Abstraction)** 实现多硬件统一接口，以及 **调度器 (Scheduler)** 如何进行跨硬件切图与任务派发。

---

## 1. 硬件后端抽象层 (Backend Abstraction)

为了使引擎核心代码不与任何特定的底层 API（如 OpenCL、Vulkan、Metal 或 Android NNAPI）强绑定，引擎采用了**工厂模式（Factory Pattern）与策略模式（Strategy Pattern）**构建硬件抽象：

```mermaid
graph TD
    EngineCore["引擎核心调度器 (Engine Scheduler)"] --> BackendInterface["硬件 Backend 统一抽象接口<br/>(Backend Virtual Base Class)"]

    BackendInterface --> CPU_BE["CPU Backend<br/>(ARM NEON SIMD 优化)"]
    BackendInterface --> GPU_BE["GPU Backend<br/>(OpenCL / Metal / Vulkan)"]
    BackendInterface --> NPU_BE["NPU Backend<br/>(Android NNAPI / iOS CoreML)"]

    CPU_BE --> CPU_Kernel["CPU Native Kernel Functions"]
    GPU_BE --> GPU_Kernel["GPU Shader Code (MSL / SPIR-V)"]
    NPU_BE --> NPU_Model["NPU Compiled Binary Graph"]
```

### 1.1 C++ 抽象虚基类设计

推理引擎中的核心 `Backend` 类定义了三个关键能力：
1. **`onCreate(const Op* op)`**：根据算子定义，在当前硬件后端创建高效的 Kernel 执行实例（如在 CPU 上创建 NEON 算子，在 GPU 上创建 Metal Pipeline）。
2. **`onAcquireBuffer(const Tensor* tensor)`**：在当前硬件显存/内存中为 Tensor 申请空间。
3. **`onCopyBuffer(const Tensor* src, Tensor* dst)`**：处理 CPU 与 GPU/NPU 异构设备间的数据同步。

---

## 2. 调度器 (Scheduler) 与异构分图派发

整张计算图并不需要死板地放在同一个硬件上运行。**调度器 (Scheduler)** 负责对拓扑排序后的 DAG 计算图进行**异构子图分割（Sub-graph Partitioning）**：

```
[ Input Tensor ]
       |
[ Op1: Image Preprocess ]  ---> 调度派发给: CPU Backend (处理逻辑复杂)
       |
[ Op2: Conv2D BackBone ]   ---> 调度派发给: NPU / GPU Backend (矩阵计算密集)
       |
[ Op3: NMS Postprocess ]   ---> 调度派发给: CPU Backend (包含大量 if-else 分支)
       |
[ Output Boxes ]
```

### 2.1 跨 Backend 内存同步与零拷贝 (Zero-Copy)

当数据从 CPU 子图切切换到 GPU 子图时，调度器会插入 `HostToDevice` 或 `DeviceToHost` 同步指令：

- **普通复制**：通过 `memcpy` 或 `clEnqueueWriteBuffer` 将 CPU 内存数据搬运至 GPU 显存。
- **统一内存 (Unified Memory / Zero-Copy)**：在 Apple Silicon（M 系列/A 系列）或高通 Android SoC 上，CPU 与 GPU 共享同一块物理 DRAM。调度器利用 `CVPixelBuffer` 或 `AHardwareBuffer` 创建共享指针，实现 **跨后端零拷贝 (Zero-Copy) 秒级同步**！

---

## 3. 实战演练：手写 Backend 抽象与 Scheduler 分发器

我们用 Python 面向对象方式实现 `Backend` 抽象基类、`CPUBackend` 与 `GPUBackend` 子类，以及 `Scheduler` 跨后端派发器。

```python
from typing import List, Dict

class Tensor:
    def __init__(self, shape: tuple, name: str):
        self.shape = shape
        self.name = name
        self.device_type = "CPU" # "CPU" or "GPU"

class Execution:
    """ 硬件 Kernel 执行基类 """
    def __init__(self, name: str):
        self.name = name
    def run(self, inputs: List[Tensor], outputs: List[Tensor]):
        raise NotImplementedError

class Backend:
    """ 硬件 Backend 抽象基类 """
    def __init__(self, device_name: str):
        self.device_name = device_name
        
    def create_execution(self, op_type: str, op_name: str) -> Execution:
        raise NotImplementedError
        
    def copy_buffer(self, src: Tensor, dst: Tensor):
        print(f"  [Memory Sync] Syncing Tensor {src.name} from {src.device_type} -> {dst.device_type}")
        dst.device_type = self.device_name

# --- CPU 后端实现 ---
class CPUExecution(Execution):
    def run(self, inputs: List[Tensor], outputs: List[Tensor]):
        print(f"    -> [CPU NEON Core] Executing {self.name} on ARM CPU SIMD")

class CPUBackend(Backend):
    def __init__(self):
        super().__init__("CPU")
    def create_execution(self, op_type: str, op_name: str) -> Execution:
        return CPUExecution(op_name)

# --- GPU 后端实现 ---
class GPUExecution(Execution):
    def run(self, inputs: List[Tensor], outputs: List[Tensor]):
        print(f"    -> [GPU Metal/OpenCL] Executing {self.name} via GPU Shader Kernel")

class GPUBackend(Backend):
    def __init__(self):
        super().__init__("GPU")
    def create_execution(self, op_type: str, op_name: str) -> Execution:
        return GPUExecution(op_name)

# --- 异构调度器 ---
class Scheduler:
    def __init__(self):
        self.backends: Dict[str, Backend] = {
            "CPU": CPUBackend(),
            "GPU": GPUBackend()
        }
        
    def schedule_and_run(self, pipeline: List[dict]):
        print("=== 开始异构计算 Scheduler 任务分发与同步 ===")
        current_device = "CPU"
        
        for task in pipeline:
            op_name = task["name"]
            op_type = task["type"]
            target_device = task["target_device"]
            
            # 1. 检测跨 Backend 设备同步
            if target_device != current_device:
                dummy_src = Tensor((1,), f"feat_of_{op_name}")
                dummy_src.device_type = current_device
                dummy_dst = Tensor((1,), f"feat_of_{op_name}")
                
                # 触发跨设备同步
                self.backends[target_device].copy_buffer(dummy_src, dummy_dst)
                current_device = target_device
                
            # 2. 从目标 Backend 创建 Kernel 并执行
            backend = self.backends[target_device]
            execution = backend.create_execution(op_type, op_name)
            execution.run([], [])
            
        print("=== 异构任务流水线执行完成 ===")

if __name__ == "__main__":
    scheduler = Scheduler()
    
    # 定义异构计算 Task 列表 (预处理用 CPU，中间主干用 GPU，NMS 后处理用 CPU)
    heterogeneous_pipeline = [
        {"name": "PreprocessOp", "type": "DecodeImage", "target_device": "CPU"},
        {"name": "YOLO_Backbone", "type": "Conv2D_Series", "target_device": "GPU"},
        {"name": "YOLO_Head", "type": "DetectionHead", "target_device": "GPU"},
        {"name": "PostprocessNMS", "type": "NMS", "target_device": "CPU"}
    ]
    
    scheduler.schedule_and_run(heterogeneous_pipeline)
```

---

## 4. 思考与课后练习

### 思考题 1：小算子切去 GPU 的“反向优化”陷阱
如果计算图中有一个极小的层（如仅包含 16 个元素的 Vector Add），调度器将其切给 GPU 运行：
* **思考**：为什么由此产生的 `HostToDevice` 内存同步与 GPU Shader Kernel Launch Overhead（启动开销）会导致模型整体运行时间反而变慢 5 倍以上？

### 思考题 2：Android NNAPI 的动态 Graph 编译
Android NNAPI 会把收到的计算图编译为特定 NPU 芯片（如 Snapdragon Hexagon DSP）的硬件二进制。
* 分析为什么推理引擎在首次运行 NNAPI 后端时必须将编译好的 Compilation Code 缓存到磁盘上（Model Cache）？

---

> [!TIP]
> **本节小结**：
> 掌握 **Backend 统一抽象** 与 **Scheduler 异构切图**，是理解 MNN / NCNN 能够在 ARM CPU、Mali GPU 与 NPU 之间自由无缝切换的核心架构所在。
