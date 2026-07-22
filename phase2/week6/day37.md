# Day 37: 计算图静态化与拓扑排序

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，移动端推理引擎为了在资源受限的硬件上达到极致性能，必须将深度学习模型从 PyTorch 动态图“冻结”并转化为**静态有向无环图（DAG - Directed Acyclic Graph）**。

今天我们将探究计算图静态化的物理收益，并使用 **Kahn 入度拓扑排序算法** 求解出无依赖冲突的底层 Task 线性执行队列。

---

## 1. 动态计算图 vs 静态计算图

```
PyTorch 动态图 (Eager Mode):
[ Python 运行时 ] --(逐行解释)--> [ 临时建图 ] --(动态申请内存)--> [ 执行算子 ]
(灵活性高，但端侧包含巨大的 Python 解释器与动态内存申请开销)

端侧引擎静态图 (Static Graph Mode):
[ 离线解析 ONNX / MNN ] --> [ 构建 DAG ] --> [ 拓扑排序 ] --> [ 内存池规划 ] --> [ 纯 C++ 极速流水线 ]
(零动态开销，完全消除运行时调度等待)
```

### 1.1 静态计算图的三大核心收益

1. **消除运行时调度开销**：所有的节点依赖与调用顺序在模型加载阶段（Setup Phase）就已经确定，执行阶段（Execute Phase）仅需线性遍历 C++ 函数指针数组。
2. **全局算子融合 (Global Operator Fusion)**：静态图允许优化器跨越多个层（如将 `Conv + Add + ReLU` 融合为单个底层算子）。
3. **全局内存复用 (Global Memory Planning)**：已知完整的生命周期后，生命周期不重叠的中间张量可以共享同一块物理内存。

---

## 2. 拓扑排序 (Topological Sort) 算法原理

在 DAG 计算图中，节点代表**算子（Operators / Layers）**，有向边代表**张量（Tensors）的数据流向**。

若存在边 $Op_A \to Op_B$，意味着 $Op_B$ 的输入依赖于 $Op_A$ 的输出。**拓扑排序**的目标就是寻找一个满足所有依赖关系的线性执行序列 $[Op_1, Op_2, \dots, Op_N]$。

### 2.1 Kahn 算法（入度表法）步骤：

```mermaid
graph TD
    Init["1. 统计 DAG 图中所有算子节点的入度 (Indegree)<br/>入度 = 未完成的输入依赖张量数"] --> PushZero["2. 将所有入度为 0 的节点 (输入 Node) 压入队列 Queue"]
    PushZero --> PopQueue["3. 从 Queue 弹出节点 u，放入 ExecList"]
    PopQueue --> Decrement["4. 遍历 u 输出张量指向的所有后续节点 v<br/>将 v 的入度 minus 1"]
    Decrement --> CheckZero{"节点 v 的入度 == 0 ?"}
    CheckZero -- 是 --> PushNext["将 v 压入 Queue"]
    CheckZero -- 否 --> Repeat
    PushNext --> Repeat["继续循环，直到 Queue 为空"]
```

---

## 3. 实战演练：手写计算图拓扑排序器

我们用 Python 手写包含残差分支（Skip Connection / Residual Block）的 DAG 节点，并实现 Kahn 拓扑排序算法。

```python
from collections import deque, defaultdict
from typing import List, Dict

class Node:
    """ 计算图节点 (Op Node) """
    def __init__(self, name: str, op_type: str):
        self.name = name
        self.op_type = op_type
        self.inputs: List['Node'] = []
        self.outputs: List['Node'] = []

    def add_edge_to(self, target_node: 'Node'):
        """ 添加有向边: self -> target_node """
        self.outputs.append(target_node)
        target_node.inputs.append(self)

def topological_sort(nodes: List[Node]) -> List[Node]:
    """
    Kahn 算法实现计算图拓扑排序
    """
    # 1. 统计每个节点的入度 (Indegree)
    indegree = {node: len(node.inputs) for node in nodes}
    
    # 2. 将所有入度为 0 的节点入队
    queue = deque([node for node in nodes if indegree[node] == 0])
    exec_order = []
    
    # 3. 队列循环
    while queue:
        curr = queue.popleft()
        exec_order.append(curr)
        
        # 遍历邻接后续节点
        for child in curr.outputs:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
                
    # 检查环
    if len(exec_order) != len(nodes):
        raise ValueError("计算图存在环 (Cycle Detected)! 不是合法的 DAG 图。")
        
    return exec_order

if __name__ == "__main__":
    # 构造一个带残差分支的 ResNet Block 计算图
    # Input -> Conv1 -> Conv2 -> Add (Residual) -> ReLU -> Output
    #   |------------------------^ (Skip Connection)
    
    n_in = Node("Input", "Input")
    n_conv1 = Node("Conv1", "Conv2D")
    n_conv2 = Node("Conv2", "Conv2D")
    n_add = Node("Add", "ElementwiseAdd")
    n_relu = Node("ReLU", "ReLU")

    # 构建拓扑连接
    n_in.add_edge_to(n_conv1)
    n_conv1.add_edge_to(n_conv2)
    n_conv2.add_edge_to(n_add)
    n_in.add_edge_to(n_add) # Skip connection
    n_add.add_edge_to(n_relu)

    all_nodes = [n_in, n_conv1, n_conv2, n_add, n_relu]
    
    # 执行拓扑排序
    sorted_execution_list = topological_sort(all_nodes)
    
    print("=== ResNet 残差 Block 拓扑排序解析结果 ===")
    for i, op in enumerate(sorted_execution_list):
        print(f"Step {i+1}: Node [{op.name:7s}] (Type: {op.op_type:15s})")
        
    print("\n[验证结论]: Input 节点最先执行，Conv1 和 Conv2 完成后才执行 Add 节点，完全满足数据依赖关系！")
```

---

## 4. 思考与课后练习

### 思考题 1：拓扑排序的多解性与多线程调度
一个 DAG 的拓扑排序序列往往是不唯一的（例如在上述例子中，多个独立的卷积分支可以有多种合法排序顺序）。
* **思考**：推理引擎可以利用这一特性，在多 CPU 核心（如 ARM 大小核架构）上开启哪些并行调度优化？

### 思考题 2：控制流 (Control Flow) 节点的挑战
当模型中包含 `If` 条件分支或 `Loop` 循环节点时：
* 思考：为什么纯粹的静态拓扑排序无法直接处理动态分支？现代推理引擎（如 MNN / ONNX Runtime）采用什么控制流 Node 扩展来解决这一问题？

---

> [!TIP]
> **本节小结**：
> 计算图静态化将动态网络解耦为确定的 DAG，而 **Kahn 拓扑排序算法** 为推理引擎生成了满足数据依赖的最优线性 C++ 执行队列。
