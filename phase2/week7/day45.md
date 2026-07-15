# Day 45: 缓存行对齐与点积优化

## 今日目标
理解内存跳跃访问带来的性能损耗，实现 Cache-friendly 的点积。

## 详细任务

### 1. Cache Line 原理 (30 min)
- **概念**：CPU 每次从内存搬运数据通常是 64 字节。
- **任务**：计算一个 64 字节的缓存行能存多少个 `float32` 权重。

### 2. 对齐访问 (Aligned Access) (60 min)
- **发现问题**：如果数据跨越了两个缓存行，CPU 需要加载两次。
- **任务**：理解 `posix_memalign` 或 `aligned_alloc` 在 C++ 中的重要性。

### 3. 实战练习 (60 min)
- **任务**：优化点积。
    - A: 1024x1024。
    - 实验：对比“跳着读（按列）”与“按行读（连续）”的代码性能比。
    - 在 NEON 循环中，确保你的 `vld1q` 加载地址是 16 字节对齐的。

## 推荐阅读
- [Cache Locality and Memory Alignment](https://lwn.net/Articles/255364/)

---
> [!NOTE]
> 记录下加速数据。点积是 Transformer 中最频繁的操作，对齐访问能让你的 MHA 模块整体提速。
