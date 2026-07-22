# Day 54: NPU 加速：Android NNAPI 基础

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，随着高通骁龙 Hexagon DSP / NPU 以及联发科 APU 的算力飙升，仅仅依赖 CPU 已经无法满足更高吞吐的端侧 AI 需求。**Android NNAPI (Neural Networks API)** 是 Android 官方提供的硬件抽象 C API。

今天我们将探究 NNAPI 的架构分层、执行生命周期，以及 MNN / TFLite 引擎集成 NNAPI 的策略。

---

## 1. Android NNAPI 体系结构分层

Android NNAPI 为上层推理框架提供了统一的硬件抽象接口，屏蔽了高通、联发科、三星等芯片厂商驱动（Vendor Drivers）的碎片化差异：

```mermaid
graph TD
    AppFramework["1. Android App / 推理框架<br/>(MNN / TFLite / ONNX Runtime)"] --> NNAPI_Runtime["2. NNAPI C Runtime (libneuralnetworks.so)<br/>提供 ANeuralNetworksModel / Compilation 接口"]
    NNAPI_Runtime --> VendorHAL["3. 芯片厂商 HAL (Hardware Abstraction Layer)<br/>(Qualcomm / MediaTek / Samsung HAL)"]
    VendorHAL --> HardwareNPU["4. 物理加速硬件<br/>(Qualcomm Hexagon DSP, APU, Mail GPU)"]
```

---

## 2. NNAPI 的 4 步执行生命周期

使用 NNAPI 进行硬件加速遵循严格的 C API 流程：

```
1. Model 构建阶段  --> 2. Compilation 编译阶段 --> 3. Execution 绑定阶段 --> 4. Compute 执行阶段
(ANeuralNetworksModel) (ANeuralNetworksCompilation) (ANeuralNetworksExecution) (startCompute)
```

### 详细步骤：

1. **构建图模型 (`ANeuralNetworksModel`)**：
   - 声明所有的输入/输出 Tensor 操作数（Operands）。
   - 添加具体的算子 Operation（如 `ANEURALNETWORKS_CONV_2D`）。
   - 调用 `ANeuralNetworksModel_finish` 锁定模型结构。

2. **硬件编译 (`ANeuralNetworksCompilation`)**：
   - 将逻辑计算图下发给目标芯片驱动，编译为硬件底层机器码。
   - 可指定偏好模式：
     - `ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER` (追求极低延迟)
     - `ANEURALNETWORKS_PREFER_LOW_POWER` (追求低功耗省电)

3. **绑定与异步计算 (`ANeuralNetworksExecution`)**：
   - 绑定输入/输出的内存首地址，调用 `ANeuralNetworksExecution_startCompute` 异步下发计算任务给 NPU。

---

## 3. 推理引擎集成 NNAPI 的工程考量

| 维度 | NNAPI 后端优势 | 潜在工程坑点与应对策略 |
| :--- | :--- | :--- |
| **功耗与发热** | NPU 功耗仅为 CPU 的 1/5，能有效防止手机过热降频 | 驱动实现可能存在 Bug $\to$ **设置白名单/黑名单机制** |
| **算力加速** | 矩阵乘法可获得 3x~8x 的硬件算力提升 | 首次编译 (Compilation) 耗时较长 $\to$ **开启磁盘 Model Cache** |
| **兼容性** | 统一 API，无需为高通/联发科分别写 SDK | 部分复杂算子不支持 $\to$ **开启 CPU Fallback 降级回退机制** |

---

## 4. 实战演练：NNAPI C API 流程仿真

我们用 Python 仿真模拟 Android NNAPI C API 的调用构建与编译过程。

```python
class NNAPIModelSimulator:
    """ 模拟 ANeuralNetworksModel C API 流程 """
    def __init__(self):
        self.operands = []
        self.operations = []
        self.finished = False

    def add_operand(self, name: str, data_type: str, shape: tuple):
        op_id = len(self.operands)
        self.operands.append({"id": op_id, "name": name, "type": data_type, "shape": shape})
        print(f"  [NNAPI Model] 增加 Operand #{op_id}: {name} ({data_type}, {shape})")
        return op_id

    def add_operation(self, op_code: str, inputs: list, outputs: list):
        self.operations.append({"code": op_code, "inputs": inputs, "outputs": outputs})
        print(f"  [NNAPI Model] 增加 Operation: {op_code} | Inputs:{inputs} -> Outputs:{outputs}")

    def finish(self):
        self.finished = True
        print("  [NNAPI Model] Calling ANeuralNetworksModel_finish()... 模型结构锁定！")

class NNAPICompilationSimulator:
    """ 模拟 ANeuralNetworksCompilation C API 流程 """
    def __init__(self, model_sim: NNAPIModelSimulator):
        self.model = model_sim
        
    def compile(self, preference: str = "PREFER_FAST_SINGLE_ANSWER"):
        print(f"\n[NNAPI Compilation]: 正在将模型下发给 NPU 驱动进行硬件编译 (Preference: {preference})...")
        print("  -> Vendor HAL 正在生成硬件 Bin 机器码...")
        print("  -> ANeuralNetworksCompilation_finish() 完成！")

if __name__ == "__main__":
    print("=== Android NNAPI C API 执行流程仿真 ===")
    
    # 1. 创建 Model
    model = NNAPIModelSimulator()
    op_in = model.add_operand("input_tensor", "TENSOR_FLOAT32", (1, 3, 224, 224))
    op_w  = model.add_operand("conv_weight",  "TENSOR_FLOAT32", (16, 3, 3, 3))
    op_out= model.add_operand("output_tensor", "TENSOR_FLOAT32", (1, 16, 224, 224))
    
    # 添加 Conv2D 算子
    model.add_operation("ANEURALNETWORKS_CONV_2D", inputs=[op_in, op_w], outputs=[op_out])
    model.finish()
    
    # 2. 创建 Compilation
    compilation = NNAPICompilationSimulator(model)
    compilation.compile("PREFER_FAST_SINGLE_ANSWER")
```

---

## 5. 思考与课后练习

### 思考题 1：NNAPI 的 CPU Fallback 回退机制
当推理引擎将一个包含 50 个算子的计算图交给 NNAPI 时，发现第 30 个算子 NPU 驱动不支持。
* **思考**：NNAPI 会如何自动将图切分为两段（一部分在 NPU 跑，一部分回退到 CPU 跑）？这会带来多大的跨设备内存同步开销？

### 思考题 2：Model Caching API (`setCompilationCaching`)
Android 10 (API 29) 引入了 `ANeuralNetworksCompilation_setCaching`。
* 分析在应用安装启动时将 NPU 编译好的二进制 code 缓存到磁盘空间，对于应用后续“秒开”的意义。

---

> [!NOTE]
> **本节小结**：
> 掌握 **Android NNAPI** 的 `Model -> Compilation -> Execution` 四步生命周期与异构 Fallback 回退机制，是在 Android 设备上调用硬件 NPU 实现低功耗加速的工程钥匙。
