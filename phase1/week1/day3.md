# Day 3: 内存布局 (Strides) 与 CPU 缓存相关性

## 今日目标
理解 NumPy 如何通过 `Strides` 在不复制数据的情况下实现形状变换。

## 详细任务

### 1. 行优先 (C) vs 列优先 (F) (45 min)
- **缓存命中**：CPU 会预取连续的内存地址（Cache Line）。
- **实验**：
    - 创建一个 10000x10000 的大矩阵。
    - 对比按行求和与按列求和的耗时差异。

### 2. Strides (步长) 的奥秘 (60 min)
- **无须复制的变换**：理解 `reshape`, `transpose`, `slice` 为什么几乎不耗时。
- **代码查看**：查看 `arr.strides` 属性。
- **实验**：使用 `arr.T.strides` 观察转置后步长发生了什么变化。

### 3. 实战练习 (60 min)
- **内存对齐思考**：
    - 如果一个算子是列优先读取的，而你的数据是行优先存储的，你会如何优化？
    - 编写一个实验，测试 `np.ascontiguousarray()` 对后续计算性能的影响。

## 推荐阅读
- [Advanced NumPy (Scientific Python Lectures)](https://lectures.scientific-python.org/advanced/advanced_numpy/index.html)
- [NumPy Strides (Official Documentation)](https://numpy.org/doc/stable/user/basics.indexing.html#strides)

---
> [!NOTE]
> 步长直觉是定制化 NPU 算子的基本功，这直接决定了你编写的 C++ Kernel 是否高效。
