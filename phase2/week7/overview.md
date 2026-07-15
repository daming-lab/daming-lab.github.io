# Week 7 Overview: 底层算子优化实战

本周我们将进入“字节级”优化的战场。你将学习如何通过 ARM NEON 指令集与 GPU 内核开发，压榨硬件的每一滴算力，让原本卡顿的模型在手机上如丝般顺滑。

## 本周目标
1. **指令集编程**：掌握 ARM NEON Intrinsic 语法，实现数据级并行。
2. **流水线调优**：理解指令依存与循环展开，减少 CPU 的“气泡”时间。
3. **缓存感知**：掌握分块 (Tiling) 技术，让 100% 的访存都命中 L1 Cache。
4. **性能平衡**：理解 Roofline 模型，具备判断算子是受算力还是带宽制约的能力。

## 每日学习路径
- [Day 43: ARM NEON 指令集 Intrinsics 入门](day43.md)
- [Day 44: 指令流水线、依存与循环展开](day44.md)
- [Day 45: 缓存行对齐下的点积优化](day45.md)
- [Day 46: 矩阵乘法之分块 (Tiling) 策略](day46.md)
- [Day 47: 卷积加速数学变换：Winograd](day47.md)
- [Day 48: GPU 并行模型 (Metal/Vulkan) 基础](day48.md)
- [Day 49: 复盘：Roofline 模型与优化天花板](day49.md)

---
**本周产出**：完成一个手写的 NEON 加速版 `DotProduct` 函数，对比原生 C++ 版本的加速比。
