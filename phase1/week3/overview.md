# Week 3 Overview: 推理机制与性能瓶颈

本周是 Phase 1 的收官周，重点从“静态结构”转向“动态运行”。我们将通过手写解码循环与优化 KV Cache，理解大模型为什么在生成长文本时会越来越慢，以及我们该如何拯救它。

## 本周目标
1. **解码算法**：掌握 Greedy Search 与采样策略 (Top-K/Top-P) 的代码实现。
2. **性能基石**：深刻理解并实现 KV Cache，这是所有端侧推理加速的核心。
3. **指标敏感性**：掌握 TTFT 与 TPS 的物理意义，具备评估模型“好坏”的专业语言。
4. **全阶段总结**：形成底层数学、架构与推理的三位一体思维图谱。

## 每日学习路径
- [Day 15: 贪婪搜索 (Greedy Search) 解码](day15.md)
- [Day 16: Prefill 预填充与 Decode 解码阶段](day16.md)
- [Day 17: KV Cache 理论推演](day17.md)
- [Day 18: 实战：手动实现 KV Cache](day18.md)
- [Day 19: 核采样 (Top-P) 与多样性控制](day19.md)
- [Day 20: 吞吐量与首词延迟的计算](day20.md)
- [Day 21: 复盘：Phase 1 基础知识地图总结](day21.md)

---
**本周产出**：一个具备缓存优化、可逐 Token 输出的 Transformer 推理 Demo。
