# Day 64: 针对端侧小模型的 System Prompt 优化

在 **AI Edge 知识图谱（基于认知图式）** 的 **交互与应用图式 (Interactive & Application Schema)** 中，我们将端侧推理引擎（MNN-LLM / llama.cpp）升级为**端侧智能定损 Agent**。由于移动端只能加载极小规模的大语言模型（SLM - Small Language Models，如 Qwen2.5-0.5B 或 Llama3.2-1B），我们必须针对小模型的特点设计极致精简的 **System Prompt 结构**。

今天我们将探究端侧小模型的注意力边界、KV Cache 前缀复用优化，以及结构化 JSON 输出控制。

---

## 1. 端侧小模型 (SLM) 的能力边界与挑战

云端 70B/405B 模型拥有极强的逻辑推理能力，能理解冗长的提示词。但端侧 0.5B / 1.5B 小模型受限于参数量：

```
云端 70B 大模型:               端侧 0.5B 小模型 (Qwen2.5-0.5B / Llama3.2-1B):
- 容忍数千字复杂 Prompt        - 注意力窗口敏感 (Attention Drift), 容易遗忘规则
- 强大的自纠错能力             - 极其依赖 Few-Shot 示例与严格 JSON 格式限定
- 上下文 KV Cache 显存充裕      - 上下文每增加 100 Token, KV Cache 显存暴涨!
```

> [!IMPORTANT]
> **端侧 Prompt 第一金律**：
> **“多写一个废话 Token，就是浪费毫秒级 Prefill 时间与珍贵的端侧显存”**。System Prompt 必须做到字字珠玑、结构固定！

---

## 2. 端侧 Prompt 优化的四大法则

1. **极简规则 (Minimal Core Directives)**：去除所有语气客套话，核心指令控制在 3 条以内。
2. **One-Shot 示例强化 (One-Shot In-Context)**：对于 0.5B 模型，提供 1 个完美的输入输出 Example，其效果胜过 1,000 字的纯文本规则描述！
3. **前缀静态固定 (Prefix Stability)**：将 System Prompt 的开头保持 100% 静态不变，以便推理引擎复用 **Static Prefill KV Cache**（Prefill 速度提升 5 倍！）。
4. **严格 JSON 模式约束 (Strict Schema Enforcement)**：显式限定输出格式为 JSON，方便底层 C++ / Java 代码进行反序列化。

---

## 3. 生产级端侧车辆定损 Agent System Prompt 模板

这是一个专门为端侧 Qwen2.5-0.5B / Llama3.2-1B 优化过的精简 Prompt 模板：

```text
<|im_start|>system
你是一个端侧车辆定损评估 Agent。根据 YOLO 检测到的坏点数据，输出 JSON 评估报告。
必须严格输出以下 JSON 结构:
{"part":"部位","damage":"缺陷类型","severity":"轻微|中度|严重","action":"钣金|喷漆|更换"}

示例:
输入: {"class":"scratch", "area_cm2":25.0, "bbox":[100,200,300,400]}
输出: {"part":"车门", "damage":"划痕", "severity":"轻微", "action":"喷漆"}
<|im_end|>
<|im_start|>user
输入: {"class":"dent", "area_cm2":120.0, "bbox":[50,80,220,300]}
<|im_end|>
<|im_start|>assistant
```

---

## 4. 实战演练：端侧 Prompt 压缩与 JSON 校验测试

我们用 Python 模拟端侧 Agent 接收 YOLO 坏点输入，构造优化后的 Prompt 并对小模型的输出进行合法性解析。

```python
import json
import re

class EdgePromptOptimizer:
    """ 端侧小模型 Prompt 构造与 JSON 校验器 """
    
    SYSTEM_PROMPT = (
        '你是一个端侧车辆定损 Agent。根据 YOLO 坏点输入，严格输出 JSON 评估报告:\n'
        '{"part":"部位","damage":"缺陷类型","severity":"轻微|中度|严重","action":"钣金|喷漆|更换"}\n\n'
        '示例:\n'
        '输入: {"class":"scratch", "area_cm2": 25.0}\n'
        '输出: {"part":"车门","damage":"划痕","severity":"轻微","action":"喷漆"}'
    )

    @classmethod
    def build_user_prompt(cls, yolo_detection: dict) -> str:
        user_json_str = json.dumps(yolo_detection, ensure_ascii=False)
        full_prompt = f"{cls.SYSTEM_PROMPT}\n\n输入: {user_json_str}\n输出:"
        return full_prompt

    @classmethod
    def parse_llm_json_output(cls, llm_raw_text: str) -> dict:
        """ 防范端侧小模型输出夹带 Markdown 文本的鲁棒解析器 """
        # 使用正则表达式提取第一个 {...} JSON 块
        match = re.search(r'\{.*?\}', llm_raw_text, re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        raise ValueError(f"小模型输出非合法 JSON: {llm_raw_text}")

if __name__ == "__main__":
    # 模拟 YOLO 检出坏点 (凹陷, 面积 120 cm2)
    yolo_input = {"class": "dent", "area_cm2": 120.0, "location": "front_bumper"}
    
    prompt = EdgePromptOptimizer.build_user_prompt(yolo_input)
    print("=== 端侧小模型 Prompt 构造结果 ===")
    print(prompt)
    print(f"\n[Prompt 长度统计]: 共 {len(prompt)} 字符 (非常精简, 极小化 KV Cache 占用!)")
    
    # 模拟端侧 0.5B 小模型返回的文本
    simulated_llm_response = '{"part":"前保险杠","damage":"凹陷","severity":"中度","action":"钣金"}'
    
    parsed_report = EdgePromptOptimizer.parse_llm_json_output(simulated_llm_response)
    print("\n=== 端侧 JSON 输出解析验证 ===")
    print(f"受损部位 : {parsed_report.get('part')}")
    print(f"缺陷类型 : {parsed_report.get('damage')}")
    print(f"严重程度 : {parsed_report.get('severity')}")
    print(f"建议措施 : {parsed_report.get('action')}")
```

---

## 5. 思考与课后练习

### 思考题 1：Grammar-based Sampling (基于语法的受控采样)
在 llama.cpp / MNN-LLM 中，提供了 GBNF (GGML BNF Grammar) 受控采样引擎。
* **思考**：如何在采样阶段直接通过 GBNF 语法树强制小模型**只能生成合法 JSON 字符**，从物理上做到 100% 消除 JSON 语法错误？

### 思考题 2：Static System Prompt 与 Prefix KV Cache 复用
如果一个 App 的 System Prompt 长度为 200 个 Token 且保持不变。
* 分析在预热阶段一次性计算好这 200 个 Token 的 KV Cache，后续每次对话直接复制 KV Cache 缓存能为端侧首 Token 延迟 (TTFT) 带来几倍的提升？

---

> [!TIP]
> **本节小结**：
> 掌握 **端侧 Prompt 极简原则**、**One-Shot 范例** 与 **正规表达式 JSON 解析**，是克服端侧 0.5B 小模型能力不足、打造高效 Agent 的核心钥匙。
