# Day 44: 指令流水线、依存与循环展开

在 **AI Edge 知识图谱** 的 **顺应与执行图式** 中，仅仅写出 NEON SIMD 矢量化代码还远远不够。如果你直接在一个简单的 `for` 循环中连续调用 NEON 指令，CPU 依然会被**数据相关性（Data Dependency）** 卡死，产生大量的**指令流水线停顿（Pipeline Hazards / Bubbles）**。

今天我们将探究 CPU 超标量流水线的物理延时，并掌握利用 **循环展开（Loop Unrolling）** 与 **多累加寄存器 (Multiple Accumulator Registers)** 彻底掩盖指令延时的硬核技巧。

---

## 1. CPU 超标量流水线与指令延迟 (Instruction Latency)

现代 ARM Cortex 处理器（如 Cortex-X4 / A720）是超标量乱序执行处理器。一条 NEON 浮点乘加指令（如 `vfmaq_f32`）的执行包含多个阶段：

```
[ Fetch 取指 ] -> [ Decode 译码 ] -> [ Issue 发射 ] -> [ Execute 向量 ALU 运算 (耗时 3~4 Cycles) ] -> [ Writeback 写回 ]
```

### 关键概念：
- **指令延迟 (Latency)**：一条指令从开始执行到产出最终结果所需的 CPU 时钟周期数。NEON 浮点乘加 `vfmaq_f32` 的 Latency 约为 **3 ~ 4 个 Cycles**。
- **吞吐率 (Throughput / Issue Rate)**：CPU 每周期可以发射新指令的数量（通常为 1 Cycle/指令）。

---

## 2. 数据依赖产生的“流水线气泡 (Pipeline Bubbles)”

假设我们编写了一个简单的点积累加循环，只使用了一个 NEON 累加寄存器 `acc`：

```cpp
// 糟糕的代码: 依赖同一个累加寄存器 acc!
for (int i = 0; i < N; i += 4) {
    float32x4_t a = vld1q_f32(A + i);
    float32x4_t b = vld1q_f32(B + i);
    acc = vfmaq_f32(acc, a, b); // <--- 数据依赖硬锁死!
}
```

### 微架构灾难：
1. **Cycle 1**：第 1 条 `vfmaq_f32` 发射，开始计算 `acc = acc + a0 * b0`。由于 Latency=4，`acc` 要在 **Cycle 5** 才能算出来。
2. **Cycle 2**：第 2 条 `vfmaq_f32` 准备发射，但它需要读取最新的 `acc`！
3. **硬件强行停顿 (Stall)**：CPU 只能在 **Cycle 2, 3, 4 强行挂起等待**。这 3 个周期里，昂贵的向量 ALU 核心完全处于空闲状态！形成了巨大的 **流水线气泡 (Bubbles)**。

```
Cycle 1: [ vfmaq_f32 (acc_new1 = acc + a0*b0) ]  <-- 正在计算中...
Cycle 2: [ STALL 气泡 (等待 acc) ]
Cycle 3: [ STALL 气泡 (等待 acc) ]
Cycle 4: [ STALL 气泡 (等待 acc) ]
Cycle 5: [ vfmaq_f32 (acc_new2 = acc_new1 + a1*b1) ]  <-- 终于可以计算第2条了
```

---

## 3. 破局之道：循环展开 + 多累加寄存器

为了让 CPU 在 Cycle 2, 3, 4 不闲着，我们可以**开辟 4 个互相独立的 NEON 累加寄存器 (`acc0`, `acc1`, `acc2`, `acc3`)**，并结合 **4x4 (16-Way) 循环展开**：

```cpp
// 高效的代码: 4 独立累加寄存器 + 16-way 循环展开!
float32x4_t acc0 = vdupq_n_f32(0);
float32x4_t acc1 = vdupq_n_f32(0);
float32x4_t acc2 = vdupq_n_f32(0);
float32x4_t acc3 = vdupq_n_f32(0);

for (int i = 0; i < N; i += 16) {
    // 1. 读取 16 个 float 元素到 4 个独立向量
    float32x4_t a0 = vld1q_f32(A + i);      float32x4_t b0 = vld1q_f32(B + i);
    float32x4_t a1 = vld1q_f32(A + i + 4);  float32x4_t b1 = vld1q_f32(B + i + 4);
    float32x4_t a2 = vld1q_f32(A + i + 8);  float32x4_t b2 = vld1q_f32(B + i + 8);
    float32x4_t a3 = vld1q_f32(A + i + 12); float32x4_t b3 = vld1q_f32(B + i + 12);

    // 2. 并行交错发射: 4 条指令彼此没有任何数据依赖!
    acc0 = vfmaq_f32(acc0, a0, b0); // Cycle 1 发射 (使用 acc0)
    acc1 = vfmaq_f32(acc1, a1, b1); // Cycle 2 发射 (使用 acc1! 无需等待 acc0)
    acc2 = vfmaq_f32(acc2, a2, b2); // Cycle 3 发射 (使用 acc2! 无需等待 acc1)
    acc3 = vfmaq_f32(acc3, a3, b3); // Cycle 4 发射 (使用 acc3! 无需等待 acc2)
}
// 最终将 4 个 acc 汇总
```

```mermaid
graph TD
    subgraph ExecutionTimeline["CPU 执行时间轴 (完全掩盖 Latency!)"]
        C1["Cycle 1: 发射 acc0 乘加 (计算中...)"] --> C2["Cycle 2: 发射 acc1 乘加 (与 acc0 无关, 零等待!)"]
        C2 --> C3["Cycle 3: 发射 acc2 乘加 (与 acc1 无关, 零等待!)"]
        C3 --> C4["Cycle 4: 发射 acc3 乘加 (与 acc2 无关, 零等待!)"]
        C4 --> C5["Cycle 5: acc0 算完了! 直接发起下一轮 acc0 乘加"]
    end
```

---

## 4. 实战演练：循环展开与多累加器点积测试

我们用 Python 模拟单累加器与 4 独立累加器（4x4 展开）在 1,000,000 维数据上的计算流程与性能差距。

```python
import numpy as np
import time

def dot_product_single_accumulator(a: np.ndarray, b: np.ndarray) -> float:
    """ 模拟单累加器 (有数据依赖) """
    n = len(a)
    vec_len = n - (n % 4)
    v_acc = np.zeros(4, dtype=np.float32)
    
    for i in range(0, vec_len, 4):
        # 单累加器依赖
        v_acc += a[i:i+4] * b[i:i+4]
        
    return np.sum(v_acc) + np.sum(a[vec_len:] * b[vec_len:])

def dot_product_unrolled_4acc(a: np.ndarray, b: np.ndarray) -> float:
    """
    模拟 4 独立累加器 + 16-way 循环展开 (完全掩盖数据依赖)
    """
    n = len(a)
    vec_len = n - (n % 16)
    
    # 开辟 4 个独立的 4-way NEON 累加寄存器
    v_acc0 = np.zeros(4, dtype=np.float32)
    v_acc1 = np.zeros(4, dtype=np.float32)
    v_acc2 = np.zeros(4, dtype=np.float32)
    v_acc3 = np.zeros(4, dtype=np.float32)
    
    for i in range(0, vec_len, 16):
        # 16-way 展开: 4 个独立运算流交错进行
        v_acc0 += a[i:i+4]     * b[i:i+4]
        v_acc1 += a[i+4:i+8]   * b[i+4:i+8]
        v_acc2 += a[i+8:i+12]  * b[i+8:i+12]
        v_acc3 += a[i+12:i+16] * b[i+12:i+16]
        
    # 汇总 4 个独立寄存器
    total_acc = v_acc0 + v_acc1 + v_acc2 + v_acc3
    total_sum = np.sum(total_acc) + np.sum(a[vec_len:] * b[vec_len:])
    return total_sum

if __name__ == "__main__":
    np.random.seed(42)
    N = 1000000
    a = np.random.normal(0, 1.0, size=(N,)).astype(np.float32)
    b = np.random.normal(0, 1.0, size=(N,)).astype(np.float32)
    
    t0 = time.perf_counter()
    res1 = dot_product_single_accumulator(a, b)
    t1 = time.perf_counter()
    t_single = (t1 - t0) * 1000
    
    t0 = time.perf_counter()
    res2 = dot_product_unrolled_4acc(a, b)
    t1 = time.perf_counter()
    t_unrolled = (t1 - t0) * 1000
    
    print("=== 指令流水线与多累加器展开优化验证 ===")
    print(f"1. 单累加器耗时        : {t_single:.2f} ms")
    print(f"2. 4-Acc 多累加器展开耗时: {t_unrolled:.2f} ms")
    print(f"加速比 (Speedup)       : {t_single / t_unrolled:.2f} x")
```

---

## 5. 思考与课后练习

### 思考题 1：寄存器溢出 (Register Spilling) 警告
在 ARM 64 位架构中有 32 个 128-bit 矢量寄存器。
* **思考**：如果我们把循环展开从 4 独立累加器暴增到 32 个独立累加器，为什么代码运行速度反而会急速剧烈下滑？

### 思考题 2：浮点数加法结合律打破
在多累加器并行汇总时，计算顺序从 $(a_0+a_1+a_2+\dots)$ 变成了 $(acc_0 + acc_1) + (acc_2 + acc_3)$。
* 浮点数在计算机中不满足严格的结合律 $(x+y)+z \neq x+(y+z)$。分析为什么这会导致多累加器版本的输出与单累加器产生末位微小浮点偏差。

---

> [!IMPORTANT]
> **本节小结**：
> 记住：**矢量化解决算力宽度，循环展开解决流水线延迟**。利用 4 独立累加寄存器消灭数据依赖，是手写 C++ NEON 高效算子的核心标准动作。
