# Day 3: 内存布局 (Strides) 与缓存

在 **AI Edge 知识图谱** 的 **同化与感性图式** 中，计算机的主内存（DRAM）本质上只是一个**一维的物理字节序列**。多维张量（如 4D 图像特征图 `[N, C, H, W]`）是如何折叠并映射到一维物理地址上的？答案就是 **内存布局与字节步长（Strides）**。

今天我们将深入推导物理寻址公式、区分 View 视图与 Copy 拷贝，并理解 Strides 如何决定 CPU Cache 命中率。

---

## 1. 内存布局：C-Contiguous (行主序) vs Fortran-Contiguous (列主序)

高维数组在一维物理内存中的排列顺序有两种主流规则：

```
2D 矩阵 [2, 3]:
[ 1, 2, 3 ]
[ 4, 5, 6 ]

C-Contiguous (C 语言/PyTorch/MNN 默认行主序 - 最后一个维度变化最快):
一维物理内存: [ 1 | 2 | 3 | 4 | 5 | 6 ]

Fortran-Contiguous (列主序 - 第一个维度变化最快):
一维物理内存: [ 1 | 4 | 2 | 5 | 3 | 6 ]
```

---

## 2. 字节步长 (Strides) 的物理寻址公式

NumPy 通过元组 `arr.strides` 记录每个维度跨越 1 个元素时在物理内存中需要**跳跃的字节数 (Bytes)**。

### 2.1 物理内存寻址公式

设张量首物理地址为 $\text{BasePtr}$，维度索引为 $(i_0, i_1, \dots, i_{k-1})$，其对应的物理字节地址为：

$$\text{Address}(i_0, i_1, \dots, i_{k-1}) = \text{BasePtr} + \sum_{j=0}^{k-1} i_j \times S_j$$

其中 $S_j$ 为第 $j$ 个维度的字节步长 `strides[j]`。

### 推导范例：
对于 Shape 为 `[2, 3]` 的 `float32` (4 字节) C-contiguous 矩阵：
- $S_1$ (列步长)：移动 1 列需跳过 1 个 `float32` $= 4 \text{ Bytes}$。
- $S_0$ (行步长)：移动 1 行需跳过 3 个 `float32` $= 3 \times 4 = 12 \text{ Bytes}$。
- `strides` 元组为 `(12, 4)`。

---

## 3. View 视图 vs Copy 拷贝

了解张量操作是否触发物理内存拷贝，对于写出高效率的端侧代码至关重要。

```mermaid
graph TD
    OpChoice{"张量变换操作类型"} --> ViewOp["1. View 视图操作 (0 字节拷贝!)<br/>reshape(), transpose(), squeeze(), slice[:]"]
    OpChoice --> CopyOp["2. Copy 拷贝操作 (高开销 Memcpy!)<br/>copy(), flatten(), 非连续 bool 掩码索引"]

    ViewOp --> ViewResult["仅修改 shape 和 strides 描述符<br/>arr.base 指向原始物理内存 Buffer"]
    CopyOp --> CopyResult["在 DRAM 中开辟全新 Buffer<br/>全量复制物理字节"]
```

---

## 4. 实战演练：Strides 推导与 View 机制验证

我们编写 Python 脚本，观察转置（`transpose`）操作如何通过仅改变 `strides` 达成零拷贝，并对比连续与非连续内存遍历的性能差异。

```python
import numpy as np
import time

def inspect_strides_and_views():
    # 创建 2D 矩阵 [3, 4] FP32 (4 Bytes)
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    
    print("=== Strides 字节步长与 View 机制检验 ===")
    print(f"原始矩阵 Shape  : {arr.shape}")
    print(f"原始矩阵 Strides: {arr.strides}  (行步长=16B, 列步长=4B)")
    print(f"是否 C-Contiguous: {arr.flags.c_contiguous}\n")
    
    # 1. 執行转置 (Transpose)
    arr_t = arr.T
    print("--- 执行转置 (arr.T) 后 ---")
    print(f"转置后 Shape   : {arr_t.shape}")
    print(f"转置后 Strides : {arr_t.strides}  (行步长=4B, 列步长=16B!)")
    print(f"转置后 C-Contig: {arr_t.flags.c_contiguous}")
    print(f"转置后 base 指针: 0x{arr_t.base.ctypes.data:x}")
    print(f"原始矩阵物理首地址: 0x{arr.ctypes.data:x}")
    print("[结论]: 转置没有发生任何物理内存复制！仅仅交换了 strides 中的数值！\n")
    
    # 2. 连续内存与非连续内存的 Cache 遍历性能对比
    large_matrix = np.ones((5000, 5000), dtype=np.float32)
    large_matrix_t = large_matrix.T # 非连续行存储
    
    # 按行累加 (连续访问)
    t0 = time.perf_counter()
    sum_contig = np.sum(large_matrix, axis=1)
    t1 = time.perf_counter()
    time_contig = (t1 - t0) * 1000
    
    # 对非连续矩阵按行累加 (跨步长跳跃访问, 高 Cache Miss)
    t0 = time.perf_counter()
    sum_non_contig = np.sum(large_matrix_t, axis=1)
    t1 = time.perf_counter()
    time_non_contig = (t1 - t0) * 1000
    
    print("=== CPU Cache Line 连续访问性能比对 ===")
    print(f"1. 连续内存按行遍历耗时  : {time_contig:.2f} ms")
    print(f"2. 非连续内存跨步长遍历耗时: {time_non_contig:.2f} ms")
    print(f"性能缩水 (Cache Miss 影响): {time_non_contig / time_contig:.2f} x 慢！")

if __name__ == "__main__":
    inspect_strides_and_views()
```

---

## 5. 思考与课后练习

### 思考题 1：`ascontiguousarray` 的物理行为
当调用 `arr_contig = np.ascontiguousarray(arr_t)`（在 PyTorch 中对应 `tensor.contiguous()`）时：
* **思考**：此时发生了什么物理行为？`arr_contig.strides` 会如何重置？

### 思考题 2：Strides 负数步长
在 NumPy 切片中写 `arr[::-1]` 实现倒序翻转：
* 分析此时 `strides` 中的步长数值为什么会变为**负数**？

---

> [!TIP]
> **本节小结**：
> 掌握 **`strides` 字节步长寻址公式** 与 **View 视图机制**，深刻理解物理内存连续性对 CPU Cache 命中的绝对影响，是写出极致 C++/Python 代码的基础。
