# Day 68: 多 Agent 协作模式与逻辑编排

## 今日目标
理解如何让多个小模型各司其职，解决复杂逻辑。

## 详细任务

### 1. Planner-Executor 模式 (45 min)
- **Planner (规划者)**：负责将用户任务拆分为子步骤。
- **Executor (执行者)**：根据子步骤调用对应的 Function 或进行生成。

### 2. 状态机 (State Machine) (45 min)
- **任务**：绘制一个简单的任务状态流转图。
    - Start -> Planning -> Executing -> Feedback -> End。

### 3. 实战练习 (60 min)
- **任务**：模拟一个复杂的 Agent。
    - 用户：“帮我查下明天的天气并提醒我带伞”。
    - Agent 1 负责提取：`{action: "get_weather", date: "tomorrow"}`。
    - Agent 2 负责条件决策：如果天气包含“雨”，执行 `set_reminder`。
- **思考**：为什么在端侧用一个小模型进行多次推理，有时比用一个大模型效果还好？

---
> [!TIP]
> 记录下 Agent 协作的 Trace 日志。这是 AI 应用从“玩具”向“生产力工具”跃迁的关键。
