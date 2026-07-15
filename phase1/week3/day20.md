# Day 20: 吞吐量与首词延迟的计算 (TPS/TTFT)

## 今日目标
学会用专业语言（Metrics）量化你的优化成果。

## 详细任务

### 1. 时间轴打点 (30 min)
- **TTFT (Time To First Token)**：指从输入到第一个字符蹦出来的时间。
- **TPOT (Time Per Output Token)**：每个新词生成的间隔时间。

### 2. 吞吐量指标 (TPS) (45 min)
- **TPS (Tokens Per Second)**：总生成的 Token 数 / 总生成时长（不含 Prefill）。
- **任务**：编写一个 Benchmark 装饰器，自动计算以上三项指标。

### 3. 实战练习 (60 min)
- **任务**：模拟不同输入长度下的性能表现。
    - 测试 Prompt 长为 32, 128, 512 的首词延迟。
    - 测试不同 Batch Size（如果你的代码支持）下的 TPS。
- **性能报告**：输出一份 TXT 文档，保存你手写模型目前的运行数据。

---
> [!IMPORTANT]
> 这些指标将伴随你的整个 AI 工程生涯，它是与面试官方交流、评价端侧算力优劣的通用语言。
