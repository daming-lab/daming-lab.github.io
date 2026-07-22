# Day 65: Function Calling (函数调用) 数值解析

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，大语言模型不仅能生成文本，更重要的能力是作为大脑进行**任务分发与工具调用（Tool Calling / Function Calling）**。

今天我们将探究端侧 Agent 如何捕获 LLM 产出的特定 Function Call JSON，解析 YOLO 传递的坏点数值（如坐标、面积、严重程度），并自动路由调用端侧本地的 C++ / Java 维修计算函数。

---

## 1. 端侧 Function Calling 闭环架构

单纯的 LLM 只是一个“文本预测器”，它无法直接访问手机系统 API 或查询本地数据库。**Function Calling 机制** 使 Agent 具备了操作物理世界的能力：

```mermaid
graph TD
    YOLO["YOLOv8 检测出坏点<br/>(划痕, 面积 45cm²)"] --> AgentInput["Agent 构造 Prompt<br/>包含可用工具: query_repair_cost(...)"]
    AgentInput --> LLM_Inference["端侧 LLM 推理<br/>(判定需要调用工具)"]
    LLM_Inference --> ToolJSON["LLM 输出 Function Call JSON:<br/>{name: 'query_repair_cost', args: {...}}"]
    ToolJSON --> AgentDispatcher["Agent 派发器 (C++/Java Native)<br/>解析 JSON 并反射调用本地 C++ 方法"]
    AgentDispatcher --> LocalDB["本地 SQLite / C++ 估算函数<br/>(查表计算得: 450 元)"]
    LocalDB --> FinalOutput["Agent 汇总生成最终定损报告"]
```

---

## 2. 工具声明 (Tools Declaration) 的极简设计

在给端侧 0.5B / 1.5B 小模型传递可调用的工具列表时，描述必须极其简洁：

```json
{
  "name": "query_repair_price",
  "description": "根据受损部位与面积查询本地维修费用",
  "parameters": {
    "type": "object",
    "properties": {
      "part": {"type": "string", "enum": ["车门", "保险杠", "引擎盖"]},
      "damage": {"type": "string", "enum": ["划痕", "凹陷", "破裂"]},
      "area_cm2": {"type": "number"}
    },
    "required": ["part", "damage", "area_cm2"]
  }
}
```

---

## 3. 数值转换：YOLO 像素数据 $\to$ 函数物理入参

YOLO 模型的输出是图像像素坐标 $[x_1, y_1, x_2, y_2]$。Agent 框架负责将其转换为真实物理参数：

$$\text{Pixel Area} = (x_2 - x_1) \times (y_2 - y_1)$$

$$\text{Physical Area (cm}^2) = \text{Pixel Area} \times \text{ScaleFactor}_{\text{camera}}$$

算出的 $\text{Physical Area}$ 被填入 `query_repair_price` 函数的 `area_cm2` 参数中，完成了从**计算机视觉数值 $\to$ 语义工具参数**的完美转换。

---

## 4. 实战演练：手写 Function Calling 派发器

我们用 Python 实现一个完整的端侧 Agent 派发器（Agent Dispatcher），捕获 LLM 输出的工具调用请求并执行本地 C++ / Python 函数。

```python
import json

# === 1. 本地可调用的真实 C++ / Python 工具函数 ===
def query_repair_price(part: str, damage: str, area_cm2: float) -> dict:
    """ 本地 C++ 数据库/函数: 查询车辆维修工时费与材料费 """
    base_rate = {"车门": 200, "保险杠": 150, "引擎盖": 300}.get(part, 200)
    damage_multiplier = {"划痕": 1.0, "凹陷": 1.8, "破裂": 2.5}.get(damage, 1.0)
    
    # 按面积加权计算
    cost = base_rate * damage_multiplier + (area_cm2 * 2.0)
    return {
        "status": "success",
        "part": part,
        "estimated_cost_yuan": round(cost, 2),
        "repair_time_hours": 1.5 if area_cm2 < 50 else 3.0
    }

# 本地工具注册表
TOOL_REGISTRY = {
    "query_repair_price": query_repair_price
}

class EdgeAgentDispatcher:
    """ 端侧 Function Calling 路由派发器 """
    
    @classmethod
    def dispatch_and_execute(cls, llm_tool_call_json_str: str) -> str:
        """ 解析 LLM 产出的 Function Call 请求并执行本地工具 """
        try:
            call_data = json.loads(llm_tool_call_json_str)
            func_name = call_data.get("name")
            args = call_data.get("arguments", {})
            
            if func_name in TOOL_REGISTRY:
                print(f"  [Agent Dispatcher]: 捕获到工具调用请求 -> 函数: '{func_name}', 参数: {args}")
                # 本地反射调用
                tool_func = TOOL_REGISTRY[func_name]
                result = tool_func(**args)
                print(f"  [Agent Dispatcher]: 本地 C++ 工具执行成功, 返回结果: {result}")
                return json.dumps(result, ensure_ascii=False)
            else:
                return json.dumps({"status": "error", "message": f"未知函数: {func_name}"})
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})

if __name__ == "__main__":
    print("=== 端侧 Agent Function Calling 路由与执行测试 ===")
    
    # 模拟端侧 LLM 产出的 Function Call JSON
    simulated_llm_tool_call = json.dumps({
        "name": "query_repair_price",
        "arguments": {
            "part": "车门",
            "damage": "划痕",
            "area_cm2": 45.5
        }
    })
    
    print(f"1. 接收到端侧 LLM 产出的 Tool Call JSON:\n{simulated_llm_tool_call}\n")
    
    # 执行派发
    exec_result_json = EdgeAgentDispatcher.dispatch_and_execute(simulated_llm_tool_call)
    
    print(f"\n2. 工具执行结果返回给 Agent:\n{exec_result_json}")
```

---

## 5. 思考与课后练习

### 思考题 1：参数类型自动校验与修复 (Sanitizer)
如果端侧小模型输出的 `area_cm2` 是字符串 `"45.5"` 而非数值 `45.5`：
* **思考**：在 Agent Dispatcher 派发层中，如何编写参数清洗器（Sanitizer）自动进行类型强转，防止 C++ 底层函数引发 `TypeMismatch` 崩溃？

### 思考题 2：Tool Call 的本地安全限制
为了防止大模型被注入攻击（Prompt Injection）触发危险的手机原生 API：
* 在注册本地工具时，应该建立怎样的白名单权限控制？

---

> [!NOTE]
> **本节小结**：
> 掌握 **Function Calling 格式解析** 与 **Agent Dispatcher 本地函数派发**，是将大模型从单纯的“聊天机器”转化为能操控手机底层硬件与数据库的“智能体 Agent”的核心枢纽。
