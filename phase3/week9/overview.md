# Week 9 Overview: 多模型显存共存管理与内存调优

本周我们将攻克端侧最难的系统级工程：如何解决 YOLO 检测模型与定损大模型并发运行时的显存/内存开销，并实现高性能的零拷贝数据桥接。

## 本周目标
1. **多模型内存共存**：设计模型加载与释放策略（YOLO 持续推理，LLM 延迟/按需加载），控制 App 峰值显存占用。
2. **零拷贝数据传递**：掌握 JNI ByteBuffer 与 Swift/C++ 指针的内存共享，实现相机图像数据与模型输入间的零拷贝。
3. **图像与文本前处理**：在 C++ 层实现高效的图像预处理 (Image2Tensor) 以及本地 Tokenizer 的移植。
4. **系统级调度与调优**：掌握 CPU 亲和性（Affinity）设置确保 AI 任务在“大核”运行，并建立内存低压（Low Memory Warning）下的模型换出机制。

## 每日学习路径
- [Day 57: JNI 高效数据传递 (ByteBuffer)](day57.md)
- [Day 58: Swift/C++ Pointers 与内存生命周期](day58.md)
- [Day 59: 多维张量预处理 (Image2Tensor)](day59.md)
- [Day 60: 端侧 Tokenizer 移植实战](day60.md)
- [Day 61: 多线程调度与 CPU 亲和性设置](day61.md)
- [Day 62: 异常监控与引擎自动重启机制](day62.md)
- [Day 63: 复盘：移动端 AI 桥接层设计规范](day63.md)

---
**本周产出**：一套生产级可用的端侧桥接层代码 `NativeBridge.cpp`。
