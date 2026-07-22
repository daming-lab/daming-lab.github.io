# Day 39: 高性能内存池分配算法

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，**内存复用与全局内存池（Memory Pool）** 是推理引擎（如 MNN、NCNN、llama.cpp）实现零内存碎片、毫秒级调度的核心保障。

今天我们将探究为什么移动端引擎绝不动态调用 `malloc`，并深入研究基于 **张量生命周期分析（Lifetime Analysis）** 的 **Greedy First-Fit 内存复用分配算法**。

---

## 1. 为什么绝对禁止在推理循环中调用 `malloc`？

如果一个神经网络在前向传播计算时，每个算子都动态申请输出内存：

```cpp
// 反面教材: 每次 forward 实时 malloc
void ConvOp::forward() {
    float* output = (float*)malloc(bytes); // 致命耗时与内存碎片!
    // ... 计算 ...
    free(output);
}
```

### 致命陷阱：
1. **频繁系统调用开销**：`malloc` 可能会引发从用户态向操作系统内核态的切换（Context Switch），带来毫秒级的额外延时。
2. **严重的内存碎片 (Memory Fragmentation)**：移动端 App 在频繁申请释放变长内存后，物理内存被切碎成不可用的微小碎片，极易引发 Android Low Memory Killer (LMK) 强制关停进程。

---

## 2. 基于张量生命周期的内存复用理论

为了消除 `malloc` 并极大降低总内存开销，推理引擎采用了 **静态全局内存池（Static Memory Pool）** 策略：在模型加载预热时（Setup Phase），一次性计算好所需的最大物理内存，并在整个运行期间复用这块内存。

### 2.1 张量生命周期 (Tensor Lifetime) 的定义

每个中间张量 $T_i$ 都有一个明确的生命周期区间 $[S_i, E_i]$：
- **$S_i$ (Start Step / 诞生时刻)**：生成该张量的算子 $Op_{\text{born}}$ 在拓扑序列中的执行步数。
- **$E_i$ (End Step / 死亡时刻)**：以该张量作为输入的**最后一个算子 $Op_{\text{last\_user}}$** 在拓扑序列中的执行步数。

```
Step 0 (Op1): 生成 T1 (S1=0)
Step 1 (Op2): 使用 T1, 生成 T2 (S2=1, T1 在此 Step 后死亡! E1=1)
Step 2 (Op3): 使用 T2, 生成 T3 (S3=2, T2 在此 Step 后死亡! E2=2)
```

> [!IMPORTANT]
> **内存共享金律**：
> **如果两个张量 $T_A$ 与 $T_B$ 的生命周期区间 $[S_A, E_A]$ 与 $[S_B, E_B]$ 完全不重叠（Disjoint），它们就可以 100% 共享相同的物理内存地址！**

---

## 3. 经典复用算法：Greedy First-Fit 算法

目前 MNN 与 NCNN 广泛使用 **Greedy First-Fit（贪心首缝匹配）算法** 来求解全局物理内存块分配：

```mermaid
graph TD
    Step1["1. 收集拓扑序列中所有中间 Tensor<br/>计算其诞生 Step S_i 与死亡 Step E_i 及 Byte 大小"] --> Step2["2. 按诞生时刻 S_i 对 Tensor 递增排序"]
    Step2 --> Step3["3. 维护一个物理 Chunk 块列表"]
    Step3 --> Step4["4. 为 Tensor_i 遍历现有的 Chunk 列表<br/>寻找无生命周期冲突且尺寸足够的 Chunk"]
    Step4 --> Check{"找到匹配的 Chunk?"}
    Check -- 是 --> Reuse["重用该物理 Chunk 地址"]
    Check -- 否 --> Create["分配一个新的物理 Chunk"]
    Reuse & Create --> NextTensor["继续处理下一个 Tensor"]
```

---

## 4. 实战演练：手写基于生命周期的内存复用规划器

我们用 Python 手写实现 `GreedyMemoryPlanner`，模拟包含残差分支的网络中 6 个中间张量的内存分配，计算相比朴素分配的显存/内存节省比例。

```python
from typing import List, Dict

class TensorLifetime:
    def __init__(self, name: str, size_bytes: int, start_step: int, end_step: int):
        self.name = name
        self.size_bytes = size_bytes
        self.start_step = start_step
        self.end_step = end_step
        self.offset = -1 # 物理内存池中的起始偏移量

class GreedyMemoryPlanner:
    """ Greedy First-Fit 内存复用规划器 """
    def __init__(self):
        self.lifetimes: List[TensorLifetime] = []

    def add_tensor(self, name: str, size_mb: float, start_step: int, end_step: int):
        size_bytes = int(size_mb * 1024 * 1024)
        self.lifetimes.append(TensorLifetime(name, size_bytes, start_step, end_step))

    def plan(self) -> int:
        """
        求解内存复用偏移量，返回总需的物理内存字节数
        """
        # 1. 按诞生时刻 start_step 排序
        sorted_tensors = sorted(self.lifetimes, key=lambda t: t.start_step)
        
        # 已分配的内存块记录: List[Tuple[offset, size, List[TensorLifetime]]]
        allocated_blocks = []
        
        total_peak_memory = 0
        
        for t in sorted_tensors:
            placed = False
            # 2. 尝试在现有已分配块中寻找可复用者
            for block in allocated_blocks:
                offset, block_size, res_tensors = block
                
                # 检查该块中是否有与当前 t 生命区间重叠的张量
                has_overlap = any(
                    not (t.end_step < existing.start_step or t.start_step > existing.end_step)
                    for existing in res_tensors
                )
                
                # 若无冲突且物理块空间足够
                if not has_overlap and block_size >= t.size_bytes:
                    t.offset = offset
                    res_tensors.append(t)
                    placed = True
                    break
                    
            # 3. 若未找到，开辟新物理块 (按当前 total_peak_memory 累加 offset)
            if not placed:
                t.offset = total_peak_memory
                total_peak_memory += t.size_bytes
                allocated_blocks.append((t.offset, t.size_bytes, [t]))

        return total_peak_memory

if __name__ == "__main__":
    planner = GreedyMemoryPlanner()
    
    # 模拟网络中 6 个中间 Tensor (占用 10MB ~ 40MB 不等)
    # T1: Step 0 -> 1 (40 MB)
    # T2: Step 1 -> 2 (30 MB)
    # T3: Step 2 -> 4 (40 MB)
    # T4: Step 2 -> 3 (20 MB)
    # T5: Step 3 -> 4 (20 MB)
    # T6: Step 4 -> 5 (10 MB)
    
    planner.add_tensor("T1_conv1_out", size_mb=40, start_step=0, end_step=1)
    planner.add_tensor("T2_conv2_out", size_mb=30, start_step=1, end_step=2)
    planner.add_tensor("T3_skip_feat", size_mb=40, start_step=2, end_step=4)
    planner.add_tensor("T4_conv3_out", size_mb=20, start_step=2, end_step=3)
    planner.add_tensor("T5_conv4_out", size_mb=20, start_step=3, end_step=4)
    planner.add_tensor("T6_final_out", size_mb=10, start_step=4, end_step=5)

    naive_total_mb = sum(t.size_bytes for t in planner.lifetimes) / (1024**2)
    reused_total_bytes = planner.plan()
    reused_total_mb = reused_total_bytes / (1024**2)
    
    print("=== 张量生命周期内存复用规划报告 ===")
    print(f"1. 朴素无复用所需总内存: {naive_total_mb:.1f} MB")
    print(f"2. Greedy 算法规划后内存: {reused_total_mb:.1f} MB")
    print(f"3. 内存体积节省比例    : {(1 - reused_total_mb/naive_total_mb)*100:.1f}%\n")
    
    print("内存分配偏移表 (Offset Allocation):")
    for t in sorted(planner.lifetimes, key=lambda x: x.start_step):
        offset_mb = t.offset / (1024**2)
        size_mb = t.size_bytes / (1024**2)
        print(f"  - [{t.name:15s}] Step [{t.start_step}->{t.end_step}] Size:{size_mb:2.0f}MB -> 内存偏移 Offset: {offset_mb:2.0f} MB")
```

---

## 5. 思考与课后练习

### 思考题 1：In-place Operations (原址操作) 的内存优化
类似 `ReLU(x)`、`ElementwiseAdd(x, y)` 算子可以直接在输入 `x` 的物理内存地址上修改并输出，这就是 **In-place 原址操作**。
* **思考**：在生命周期规划器中，如何标记原址操作节点使输出 Tensor 的诞生命周期起点与输入 Tensor 的终止终点完美衔接？

### 思考题 2：动态 Batch 与 SeqLen 导致物理 Block 暴涨
如果在端侧推理时输入序列长度（SeqLen）从 32 突然变为了 512，原预分配的内存池不够用：
* 推理引擎是直接销毁重新跑一遍 `GreedyMemoryPlanner`，还是采用倍数扩容（Capacity Growth Multiplier = 1.5x）策略？

---

> [!TIP]
> **本节小结**：
> 掌握 **张量生命周期分析（Lifetime Analysis）** 与 **Greedy First-Fit 分配算法**，是理解 MNN / NCNN 在端侧实现“零内存碎片、零动态 `malloc` 延迟”的关键技术。
