# Day 41: Shape 推导与缓冲区自动分配

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，移动端 AI 应用（如实时相机图像处理或 LLM 动态 Prompt 对话）面临的一个现实要求是：**输入数据的 Shape 是动态可变的**。

今天我们将探究移动端推理引擎如何将推理拆分为 **Setup（准备）与 Execute（执行）** 两大阶段，并实现基于 `onResize()` 钩子的全网 Shape 推导与缓冲区自动重新派发。

---

## 1. 引擎运行时的两阶段分离模式

为了兼顾“对动态输入的适应性”与“流式执行的高吞吐”，现代推理引擎（MNN、NCNN、TFLite）采用了严格的两阶段分离：

```mermaid
graph TD
    subgraph Phase1["1. 准备/调整阶段 (Setup / Resize Phase) - 仅在输入尺寸改变时触发 1 次"]
        InputSize["输入尺寸改变 (如 224x224 -> 448x448)"] --> OpResize["遍历算子 onResize() 钩子<br/>自顶向下传播推导所有 Tensor Shape"]
        OpResize --> RePlan["重新调用 Memory Pool 规划器<br/>调整物理 Buffer 尺寸与地址 Offset"]
    end

    subgraph Phase2["2. 极速执行阶段 (Execution Phase) - 循环执行 N 次"]
        RePlan --> Exec["纯 C++ / NEON 算子执行<br/>(零 Shape 运算, 零 malloc 开销)"]
        Exec -.->|下一帧输入 (尺寸不变)| Exec
    end
```

---

## 2. 算子 `onResize()` 钩子函数与尺寸传播

在算子基类中，`onResize()` 负责根据 Input Tensors 的当前 Shape，计算并设定 Output Tensors 的真实 Shape：

### 2.1 常见算子的 Shape 推导公式

1. **Conv2D 卷积算子**：
   $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2 \times p - k}{s} \right\rfloor + 1$$
   $$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2 \times p - k}{s} \right\rfloor + 1$$

2. **Reshape / Transpose 算子**：
   - 物理张量尺寸（字节数）不变，仅修改 `Strides` 步长元组。

3. **Concat (通道拼接) 算子**：
   - 保持 $H, W$ 不变，将拼接轴的 Channel 进行累加：$C_{\text{out}} = \sum_{i} C_{\text{in\_i}}$。

---

## 3. 实战演练：手写 Shape 推导与 Memory 重派发引擎

我们用 Python 编写包含 `onResize()` 钩子的算子类与引擎控制逻辑，演示当输入尺寸发生变化时全网 Shape 推导与缓冲区自动重派发。

```python
import numpy as np
from typing import List, Dict

class Tensor:
    def __init__(self, name: str):
        self.name = name
        self.shape = ()
        self.size_bytes = 0
        self.offset = 0

class OpBase:
    def __init__(self, name: str):
        self.name = name
        self.inputs: List[Tensor] = []
        self.outputs: List[Tensor] = []

    def on_resize(self):
        """ Shape 推导钩子 """
        raise NotImplementedError

class Conv2DOp(OpBase):
    def __init__(self, name: str, out_c: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(name)
        self.out_c = out_c
        self.k = kernel_size
        self.s = stride
        self.p = padding

    def on_resize(self):
        in_shape = self.inputs[0].shape
        b, in_c, h_in, w_in = in_shape
        
        h_out = (h_in + 2 * self.p - self.k) // self.s + 1
        w_out = (w_in + 2 * self.p - self.k) // self.s + 1
        
        out_shape = (b, self.out_c, h_out, w_out)
        self.outputs[0].shape = out_shape
        # 假定 FP32 (4 Bytes)
        self.outputs[0].size_bytes = b * self.out_c * h_out * w_out * 4
        print(f"  [Op: {self.name}] Shape 推导: Input:{in_shape} -> Output:{out_shape} ({self.outputs[0].size_bytes/1024:.1f} KB)")

class DynamicEngine:
    def __init__(self):
        self.ops: List[OpBase] = []
        self.tensors: Dict[str, Tensor] = {}
        self.allocated_buffer_size = 0

    def resize_input(self, new_input_shape: tuple):
        """ 当输入尺寸改变时被显式调用 """
        print(f"\n=== 输入尺寸改变为: {new_input_shape} | 开始全网 Shape 推导 ===")
        self.tensors["input"].shape = new_input_shape
        self.tensors["input"].size_bytes = int(np.prod(new_input_shape) * 4)
        
        # 1. 沿拓扑顺序触发 on_resize
        total_needed_bytes = 0
        for op in self.ops:
            op.on_resize()
            
        # 2. 简易模拟自动内存规划
        for t_name, t in self.tensors.items():
            total_needed_bytes += t.size_bytes
            
        self.allocated_buffer_size = total_needed_bytes
        print(f"=== 尺寸调整完毕 | 自动重新派发总内存缓冲区: {self.allocated_buffer_size / (1024**2):.2f} MB ===")

if __name__ == "__main__":
    engine = DynamicEngine()
    
    # 构建网络: Input -> Conv1 -> Conv2
    t_in = Tensor("input")
    t_mid = Tensor("mid")
    t_out = Tensor("output")
    
    conv1 = Conv2DOp("conv1", out_c=16, kernel_size=3, stride=2, padding=1)
    conv1.inputs.append(t_in); conv1.outputs.append(t_mid)
    
    conv2 = Conv2DOp("conv2", out_c=32, kernel_size=3, stride=2, padding=1)
    conv2.inputs.append(t_mid); conv2.outputs.append(t_out)
    
    engine.ops = [conv1, conv2]
    engine.tensors = {"input": t_in, "mid": t_mid, "output": t_out}
    
    # 1. 首次准备: 224x224 尺寸
    engine.resize_input((1, 3, 224, 224))
    
    # 2. 第二次准备: 动态切换到高清 448x448 相机流
    engine.resize_input((1, 3, 448, 448))
```

---

## 4. 思考与课后练习

### 思考题 1：NPU 端“固定 Shape”编译约束
在车载 NPU 或 NXP 边缘芯片部署中，通常强行要求输入的 Shape 是固定写死的。
* **思考**：如果输入的图像分辨率低于固定尺寸，如何在不重新 compile 编译网络的前提下通过零填充（Zero Padding）适配硬件？

### 思考题 2：LLM Prefill 阶段的动态 KV Cache 分配
在大语言模型的 Prefill 阶段，用户输入的 Prompt 长度可能从 16 到 4096 动态变化。
* 结合 Day 39 的内存池算法，分析频繁改变 Prompt 长度对 KV Cache 物理预分配块的影响。

---

> [!NOTE]
> **本节小结**：
> 两阶段分离（Setup vs Execute）是推理引擎处理动态 Shape 的核心机制。通过 `onResize()` 钩子的自顶向下传播，实现了零运行时开销的缓冲区自动重派发。
