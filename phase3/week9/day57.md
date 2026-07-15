# Day 57: JNI 高效数据传递 (Direct ByteBuffer)

## 今日目标
避免 Java 与 C++ 之间低效的数据拷贝，实现“秒传”海量张量。

## 详细任务

### 1. 拷贝性能瓶颈 (30 min)
- **发现问题**：频繁调用 `GetFloatArrayElements` 会导致巨大的内存拷贝开销与 GC 压力。
- **方案**：使用 `Direct ByteBuffer`，让 Java 与 C++ 共享同一块内存地址。

### 2. JNI 实现细节 (60 min)
- **任务**：编写 JNI C++ 代码。
    - 使用 `env->GetDirectBufferAddress(buffer)` 获取指针。
    - 验证 C++ 对该地址的修改是否能实时反映在 Java 端的 `float[]` 视图中。

### 3. 实战练习 (60 min)
- **任务**：性能测试。
    - 传递一个 10MB 的张量。
    - 对比 `jfloatArray` 方式与 `DirectBuffer` 方式的耗时。
- **思考**：在多任务并发环境下，如何确保 ByteBuffer 访问的线程安全性？

## 推荐阅读
- [JNI Tips on Direct Buffers](https://developer.android.com/training/articles/perf-jni#get-direct-buffer)

---
> [!IMPORTANT]
> 记录下加速比。在处理多模态图像输入或长序列推理时，零拷贝技术能省下宝贵的数十毫秒。
