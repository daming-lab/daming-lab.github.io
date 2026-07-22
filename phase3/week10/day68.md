# Day 68: 多 Agent 协作模式与逻辑编排

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，当我们面对复杂的端侧业务（如车辆坏点检测 $\to$ 维修费率检索 $\to$ 系统硬件控制 $\to$ 格式化定损报告导出）时，让单个 0.5B / 1.5B 小模型承担所有任务往往会导致“思维混乱”。

今天我们将探究 **多 Agent 协作架构（Planner-Executor Pattern）**，通过管道化数据流（Context Pipeline）与有限状态机（FSM）编排高效的端侧 AI 团队。

---

## 1. 为什么端侧需要多 Agent 分工协作？

在云端，我们可以用 70B 模型一个 Prompt 解决复杂多任务。但端侧 0.5B 小模型就像一个“专项初级助手”，**分工明确的专门化 Agent 效果远超多功能全能 Agent**：

```mermaid
graph LR
    YOLO_Input["YOLO 坏点数据"] --> AgentA["Agent A: 视觉解析员<br/>(专注于清洗格式化坐标与面积)"]
    AgentA -- JSON 管道 --> AgentB["Agent B: 费率算量员<br/>(专注于本地 RAG & 工具调用)"]
    AgentB -- JSON 管道 --> AgentC["Agent C: 报告撰写员<br/>(专注于排版优雅的定损文本)"]
    AgentC --> FinalPDF["输出定损评估报告 (PDF / HTML)"]
```

### 多 Agent 的三大物理优势：
1. **彻底规避 Task 混淆**：Agent A 只管解析，Agent B 只管算账，Agent C 只管文字，每个 Agent 的 System Prompt 控制在 50 字以内！
2. **极小化 KV Cache 显存**：不需要维护一个巨大的多轮对话上下文，子 Task 完成后**立即清空上一个 Agent 的上下文**。
3. **高可测试性**：每个 Agent 的输入输出都是严格的 JSON，可针对单一 Agent 进行独立单元测试。

---

## 2. 有限状态机 (FSM) 逻辑编排

为了防止多 Agent 之间发生死循环调度，端侧 Agent 框架使用 **有限状态机 (Finite State Machine)** 掌控全局流程：

```
[ State: IDLE ] ---> (YOLO 坏点事件) ---> [ State: ANALYZING (Agent A) ]
                                                   │
                                                   ▼
[ State: REPORT_GEN (Agent C) ] <--- [ State: COSTING (Agent B & RAG) ]
         │
         ▼
[ State: COMPLETE (挂起释放显存) ]
```

---

## 3. 实战演练：手写端侧 Multi-Agent 编排管线

我们用 Python 实现包含 Agent A、Agent B 与 Agent C 的端侧多 Agent 串行工作流管道。

```python
import json

class AgentA_VisionAnalyzer:
    """ Agent A: 负责清洗 YOLO 提取的数据 """
    def run(self, raw_yolo_data: dict) -> dict:
        print("  [Agent A - 视觉解析员]: 正在清洗 YOLO 图像框数据...")
        cls_name = raw_yolo_data.get("class", "unknown")
        bbox = raw_yolo_data.get("bbox", [0, 0, 0, 0])
        # 换算物理面积
        area_cm2 = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) * 0.1
        return {
            "clean_damage_type": "划痕" if cls_name == "scratch" else "凹陷",
            "calculated_area_cm2": round(area_cm2, 1),
            "location_zone": "左侧前车门"
        }

class AgentB_CostCalculator:
    """ Agent B: 负责调用 RAG 与维修估算 """
    def run(self, cleaned_data: dict) -> dict:
        print("  [Agent B - 费率算量员]: 正在查询本地 RAG 数据库并计算价格...")
        damage = cleaned_data["clean_damage_type"]
        area = cleaned_data["calculated_area_cm2"]
        
        # 模拟本地 RAG 查表
        unit_price = 15.0 if damage == "划痕" else 25.0
        total_cost = 200.0 + (area * unit_price)
        
        cleaned_data["estimated_cost_yuan"] = round(total_cost, 2)
        cleaned_data["suggested_action"] = "局部喷漆修补"
        return cleaned_data

class AgentC_ReportGenerator:
    """ Agent C: 负责撰写输出排版 """
    def run(self, final_data: dict) -> str:
        print("  [Agent C - 报告撰写员]: 正在生成最终客户定损报告...\n")
        report = (
            f"=== 🚗 智能车辆损伤评估报告 ===\n"
            f"- 受损区域: {final_data['location_zone']}\n"
            f"- 缺陷类型: {final_data['clean_damage_type']} (受损面积约 {final_data['calculated_area_cm2']} cm²)\n"
            f"- 预估费用: ￥{final_data['estimated_cost_yuan']} 元\n"
            f"- 维修建议: {final_data['suggested_action']}\n"
            f"--------------------------------"
        )
        return report

class MultiAgentPipeline:
    """ Multi-Agent 编排中枢 """
    def __init__(self):
        self.agent_a = AgentA_VisionAnalyzer()
        self.agent_b = AgentB_CostCalculator()
        self.agent_c = AgentC_ReportGenerator()

    def execute_workflow(self, yolo_event: dict) -> str:
        print("=== 启动端侧 Multi-Agent 协作工作流 ===")
        # 管道式流转
        data_a = self.agent_a.run(yolo_event)
        data_b = self.agent_b.run(data_a)
        final_report = self.agent_c.run(data_b)
        return final_report

if __name__ == "__main__":
    yolo_detection_event = {
        "class": "scratch",
        "bbox": [100, 150, 300, 250],
        "confidence": 0.94
    }
    
    pipeline = MultiAgentPipeline()
    report_output = pipeline.execute_workflow(yolo_detection_event)
    print(report_output)
```

---

## 5. 思考与课后练习

### 思考题 1：多 Agent 显存隔离
在端侧 1.5B 模型上运行多 Agent 时，每个 Agent 是否需要各自加载一个大模型？
* **思考**：为什么应该共享**同一个物理大模型实例**，仅在运行时动态切换不同的 `System Prompt`？

### 思考题 2：Agent 异常回退 (Fallback State)
如果 Agent B 在查询本地 RAG 时因为数据缺失抛出异常：
* 有限状态机应该如何将流程优雅回退至默认的安全兜底算量逻辑，而不是中断整个工作流？

---

> [!TIP]
> **本节小结**：
> 掌握 **Planner-Executor 多 Agent 分工** 与 **上下文管道流转**，是解决端侧小模型能力受限、构建稳定复杂的端侧 AI 业务系统的标准架构方案。
