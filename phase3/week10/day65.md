# Day 65: Function Calling (函数调用) 实现

## 今日目标
理解如何将自然语言映射到具体的程序函数。

## 详细任务

### 1. Schema 定义 (45 min)
- **任务**：编写函数描述。
    - 名称：`open_flashlight`。
    - 参数：`brightness` (int)。
- **理解**：模型并不直接执行函数，而是返回一个包含了参数的结构体。

### 2. 输出解析器 (45 min)
- **难点**：端侧模型输出可能不规范。
- **任务**：编写带正则容错的 JSON 解析器，提取 `function_name` 和 `args`。

### 3. 实战练习 (60 min)
- **任务**：
    - 给定 Query：“帮我把手电筒调到最亮”。
    - 使用本地模型通过 Prompt 触发 `open_flashlight` 的 JSON 输出。
    - 编写 Mock 代码捕获该输出并打印“硬件已执行：调亮手电筒”。

## 推荐阅读
- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)

---
> [!IMPORTANT]
> 记录下你的函数描述模板。Function Calling 是 Agent 能在手机上指挥硬件的唯一桥梁。
