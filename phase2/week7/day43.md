# Day 43: ARM NEON 指令集 Intrinsics 入门

在 **AI Edge 知识图谱（基于认知图式）** 的 **顺应与执行图式 (Accommodation & Execution Schema)** 中，经过了前面的计算图优化与内存池规划后，我们要深入字节与寄存器层，写出极致性能的底层算子。几乎所有的移动端设备（智能手机、车机、IoT 盒子）都搭载了 ARM 处理器。

今天我们将学习 **SIMD（单指令多数据流）** 的物理原理，并掌握 **ARM NEON Intrinsics** 指令集编程。

---

## 1. SIMD 矢量计算的微架构物理原理

在传统的 C++ 标量代码中，CPU 处理数据是“单打独斗”的（SISD - Single Instruction Single Data）：

```
标量计算 (Scalar):
Cycle 1: c[0] = a[0] * b[0]
Cycle 2: c[1] = a[1] * b[1]
Cycle 3: c[2] = a[2] * b[2]
Cycle 4: c[3] = a[3] * b[3]
(处理 4 个 float 元素需要 4 次独立的 CPU 执行周期)
```

### ARM NEON 矢量计算 (SIMD - Single Instruction Multiple Data)：
在 64 位 ARMv8 / ARMv9 架构中，CPU 拥有 32 个专门的 **128-bit 矢量寄存器 (`v0` ~ `v31` 或 `q0` ~ `q31`)**：

```
128-bit NEON 寄存器 (float32x4_t):
[  float32 (32b)  |  float32 (32b)  |  float32 (32b)  |  float32 (32b)  ]

NEON 矢量计算:
Cycle 1: [c0, c1, c2, c3] = [a0, a1, a2, a3] * [b0, b1, b2, b3] (一条指令搞定!)
```

> [!TIP]
> **物理算力翻倍**：
> 一条 NEON 指令能够**同时对 4 个 FP32 浮点数（或 8 个 FP16 半精度、16 个 INT8 整数）进行并行加乘**，理论算力吞吐量直接提升 4 ~ 16 倍！

---

## 2. ARM NEON Intrinsics 核心语法与常用 API

在 C/C++ 开发中，我们不需要直接手写汇编，而是调用编译器提供的 API（**NEON Intrinsics**，定义在 `#include <arm_neon.h>` 头文件中）：

### 2.1 核心数据类型

- `float32x4_t`: 包含 4 个 32-bit `float` 的 128 位向量。
- `float16x8_t`: 包含 8 个 16-bit `fp16` 的 128 位向量（需硬件支持 FP16）。
- `int8x16_t`  : 包含 16 个 8-bit `int8` 的 128 位向量。

### 2.2 核心指令 API 命名规范

NEON 指令格式遵循固定的命名结构：`v[op][qualifier]_[type]`
- `v`: 代表 Vector 矢量指令。
- `ld1` / `st1`: 代表 Load（加载）/ Store（存储）。
- `q`: 代表 128-bit Quad 寄存器（若无 `q` 则代表 64-bit 寄存器）。
- `f32`: 代表 32-bit 浮点数。

| NEON Intrinsics API | 物理硬件含义 | 说明 |
| :--- | :--- | :--- |
| `vld1q_f32(ptr)` | 向量内存加载 | 从连续内存地址 `ptr` 一次性读取 4 个 float 到 NEON 寄存器 |
| `vst1q_f32(ptr, vec)` | 向量内存写入 | 将 NEON 寄存器中的 4 个 float 一次性写入 `ptr` 内存 |
| `vaddq_f32(a, b)` | 4-Way 向量加法 | 计算 $a_i + b_i \quad (i=0..3)$ |
| `vmulq_f32(a, b)` | 4-Way 向量乘法 | 计算 $a_i \times b_i \quad (i=0..3)$ |
| `vfmaq_f32(a, b, c)` | 4-Way 融合乘加 (FMA) | 极其重要！计算 $a_i + (b_i \times c_i)$，一步完成乘加 |
| `vaddvq_f32(vec)` | 向量内部归约求和 | 计算 $vec[0] + vec[1] + vec[2] + vec[3]$ 输出标量 |

---

## 3. 实战演练：手写 NEON 点积加速与对比

我们用 Python 模拟实现 C++ NEON Intrinsics 4-way 矢量化的 `DotProduct`（点积）逻辑，并与原生标量循环进行加速比对比。

```python
import numpy as np
import time

def dot_product_scalar(a: np.ndarray, b: np.ndarray) -> float:
    """ 标量循环: 逐个元素相乘相加 """
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc

def dot_product_neon_simd_simulation(a: np.ndarray, b: np.ndarray) -> float:
    """
    模拟 ARM NEON Intrinsics 4-way SIMD 矢量化点积逻辑
    """
    n = len(a)
    vec_len = n - (n % 4) # 4 的倍数部分
    
    # 模拟 NEON 128-bit 累加寄存器 float32x4_t
    v_acc = np.zeros(4, dtype=np.float32)
    
    # 1. 主循环: 每次步进 4 个 float 元素 (4-Way SIMD)
    for i in range(0, vec_len, 4):
        # 模拟 vld1q_f32 读取
        va = a[i:i+4]
        vb = b[i:i+4]
        # 模拟 vfmaq_f32 融合乘加: v_acc += va * vb
        v_acc += va * vb
        
    # 2. 向量内部归约求和: 模拟 vaddvq_f32(v_acc)
    total_sum = np.sum(v_acc)
    
    # 3. 尾数处理 (Tail Handling): 处理多出来的不到 4 个的元素
    for i in range(vec_len, n):
        total_sum += a[i] * b[i]
        
    return total_sum

if __name__ == "__main__":
    np.random.seed(42)
    N = 1000003 # 100 万加 3 个元素 (测试 4-way 并行与尾数处理)
    vec_a = np.random.normal(0, 1.0, size=(N,)).astype(np.float32)
    vec_b = np.random.normal(0, 1.0, size=(N,)).astype(np.float32)
    
    # 1. 标量点积
    t0 = time.perf_counter()
    res_scalar = dot_product_scalar(vec_a, vec_b)
    t1 = time.perf_counter()
    time_scalar = (t1 - t0) * 1000
    
    # 2. NEON SIMD 点积
    t0 = time.perf_counter()
    res_neon = dot_product_neon_simd_simulation(vec_a, vec_b)
    t1 = time.perf_counter()
    time_neon = (t1 - t0) * 1000

    print("=== ARM NEON 4-Way SIMD 点积优化验证 ===")
    print(f"数据量: {N} 个 float 元素")
    print(f"1. 标量循环耗时  : {time_scalar:.2f} ms | 结果: {res_scalar:.4f}")
    print(f"2. NEON 4-way 耗时: {time_neon:.2f} ms | 结果: {res_neon:.4f}")
    print(f"加速比 (Speedup): {time_scalar / time_neon:.2f} x")
    print(f"数值绝对偏差      : {abs(res_scalar - res_neon):.6e}")
```

---

## 4. 思考与课后练习

### 思考题 1：尾数处理 (Tail Handling)
在上述代码中，若向量维度 $N = 1003$，`vec_len = 1000`，剩余的 3 个元素无法凑成一个 4-way 向量。
* **思考**：在真正的 C++ NEON 算子编写中，除了使用标量循环处理尾数，还可以采用什么掩码遮罩（Vector Masking / Load Padding）技巧一次性载入？

### 思考题 2：INT8 扩展乘加 (`vmlal_s8`)
当计算两个 `int8x16_t` (INT8) 向量相乘时，乘积可能会超出 INT8 表示范围发生溢出。
* 查询 ARM NEON 指令集：NEON 提供了什么扩展指令（如 `vmlal_s8`）在乘法时自动将 8-bit 结果扩展提升为 16-bit (`int16x8_t`) 避免溢出？

---

> [!TIP]
> **本节小结**：
> 掌握 **ARM NEON 128-bit 矢量寄存器** 与 **4-way Intrinsics API（`vld1q`, `vfmaq`）**，是榨干 ARM CPU 物理算力的第一步。
