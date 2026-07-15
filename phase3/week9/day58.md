# Day 58: Swift/C++ Pointers 与内存生命周期

## 今日目标
掌握 iOS 平台下 Swift 与推理引擎的高效数据交换。

## 详细任务

### 1. Swift 调用 C++ (45 min)
- **任务**：使用 `UnsafeMutablePointer`。
    - 编写 Swift 脚本，将数组地址传递给 C++ 的 `float*` 接口。
- **安全性**：理解如何使用 `withUnsafeMutableBufferPointer` 确保内存地址在函数调用期间不被位移。

### 2. 内存生命周期管理 (45 min)
- **发现问题**：如果推理是异步的，主线程的 Swift Buffer 可能已经销毁，而 C++ 仍在读取。
- **方案**：手动管理 `malloc/free` 或使用 `shared_ptr`。

### 3. 实战练习 (60 min)
- **任务**：
    - 在 Swift 中申请一个 1MB 的 `Data` 对象。
    - 通过桥接层将其投射为推理引擎的输入 Tensor。
    - 验证输出结果的正确性。
- **思考**：在 iOS 的 `ARC` 机制下，如何防止因为内存泄漏导致 App 闪退？

---
> [!TIP]
> 记录下你在 Swift 内存管理上的坑点。iOS 的稳定性对“内存泄露”零容忍，任何 small leak 都会导致线上的 OOM。
