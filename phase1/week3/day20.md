# Day 20: 吞吐量与首词延迟的计算 (TPS/TTFT)

在 **AI Edge 知识图谱** 中，具备对大模型性能的精确定量测量能力，是建立 **评估图式 (Metrics Schema)** 的收官之作。当你在端侧部署模型、进行量化压缩（Phase 2）或编写 C++/NEON 算子（Phase 3）时，**TTFT**、**TPOT** 与 **TPS** 是衡量优化成败、与架构师及面试官交流的通用工程语言。

今天我们将梳理全套大模型 Performance Metrics 指标体系，推算硬件理论极限，并动手编写一个专业的性能打点测量工具（Profiler）。

---

## 1. 大模型核心性能指标体系 (Metrics Architecture)

一个完整的大模型推理时间轴可以划分为以下节点：

```
[请求发起 t_0] -------- (Prefill 阶段) --------> [首词输出 t_1] -- (Decode Step 1) --> [词 2] ... --> [词 N]
               |                                           |                                      |
               |<-------------- TTFT 延迟 ---------------->|<------------- Decode 阶段 ----------->|
```

### 1.1 首词延迟 (TTFT - Time To First Token)
- **定义**：从用户提交 Prompt 输入，到模型生成并输出**第一个字符**所经历的时间（单位：毫秒 ms）。
- **物理组成**：
  $$\text{TTFT} = t_{\text{input\_tokenize}} + t_{\text{prefill\_inference}} + t_{\text{first\_sampling}} + t_{\text{system\_overhead}}$$
- **用户体验意义**：决定了交互的“响应速度感”。用户在等待回答时最敏感的正是这个指标（理想情况下端侧应控制在 $< 500\text{ ms}$ 内）。

---

### 1.2 逐词间隔时间 (TPOT - Time Per Output Token)
- **定义**：在 Decode 解码阶段，生成后续每个新 Token 的平均耗时（单位：毫秒 ms / Token）。
- **计算公式**：
  $$\text{TPOT} = \frac{\text{Total Decode Time}}{N_{\text{generated}} - 1} = \frac{\sum_{i=2}^{N} (t_i - t_{i-1})}{N - 1}$$
- **用户体验意义**：决定了文本在屏幕上“流式打字”的顺滑程度。当 $\text{TPOT} < 50\text{ ms}$（相当于人眼阅读速度 20 词/秒）时，用户感知的阅读体验极佳。

---

### 1.3 吞吐量 (TPS - Tokens Per Second)
- **定义**：模型在 Decode 阶段每秒钟能够生成的 Token 数量（单位：Tokens/s）。
- **计算公式**：
  $$\text{TPS} = \frac{1}{\text{TPOT}} = \frac{N_{\text{generated}} - 1}{\text{Total Decode Time}}$$

---

### 1.4 端到端总延迟 (Total Latency)
- **定义**：生成整段回答的总耗时。
  $$\text{Total Latency} = \text{TTFT} + (N - 1) \times \text{TPOT}$$

---

## 2. 端侧 SoC 吞吐率 (TPS) 物理天花板推算

根据 Day 16 的 Roofline 模型，由于 Decode 阶段是严重的 **Memory-bound (访存密集型)**，我们可以直接根据芯片的**物理内存带宽上限**推算出模型在端侧运行的 **TPS 绝对上限**：

$$\text{TPS}_{\text{max}} \approx \frac{\text{SoC Effective Memory Bandwidth (GB/s)}}{\text{Model Weight Footprint (GB)}}$$

### 实测物理案例：
以配备 **Snapdragon 8 Gen 3** (实测 LPDDR5X 带宽 $\approx 68\text{ GB/s}$) 的旗舰智能手机为例：

1. **运行 7B FP16 模型 ($14\text{ GB}$ 体积)**：
   $$\text{TPS}_{\text{max}} = \frac{68\text{ GB/s}}{14\text{ GB}} \approx 4.85\text{ Tokens/s}$$
   *(体验：生成缓慢，有明显停顿感)*

2. **运行 7B INT4 量化模型 ($3.5\text{ GB}$ 体积)**：
   $$\text{TPS}_{\text{max}} = \frac{68\text{ GB/s}}{3.5\text{ GB}} \approx 19.42\text{ Tokens/s}$$
   *(体验：如丝般顺滑，超越人类阅读速度)*

> [!NOTE]
> **结论**：这正是为什么移动端大模型部署**必须进行 INT4/INT8 量化**的终极物理原因——并不是为了省存储空间，而是为了降低内存搬运量，提升 TPS 吞吐率！

---

## 3. 实战演练：手写 LLMPerformanceProfiler 工具

在精确测量端侧性能时，必须排除 Python 垃圾回收、初始化预热（Warm-up）以及计时器精度的干扰。我们编写一个通用的性能测量工具类。

```python
import time
import numpy as np

class LLMPerformanceProfiler:
    def __init__(self, name: str = "Edge-LLM-Bench"):
        self.name = name
        self.reset()
        
    def reset(self):
        self.t_start = 0.0
        self.t_prefill_end = 0.0
        self.token_timestamps = []
        self.prompt_len = 0
        
    def mark_start(self, prompt_len: int):
        """ 记录请求发起点 """
        self.reset()
        self.prompt_len = prompt_len
        self.t_start = time.perf_counter()
        
    def mark_prefill_end(self):
        """ 记录 Prefill 结束，即第一个 Token 产生时刻 """
        self.t_prefill_end = time.perf_counter()
        self.token_timestamps.append(self.t_prefill_end)
        
    def mark_token(self):
        """ 每生成一个新 Token 打点一次 """
        self.token_timestamps.append(time.perf_counter())
        
    def generate_report(self) -> dict:
        if len(self.token_timestamps) == 0:
            raise RuntimeError("尚无打点数据！")
            
        # 1. 计算 TTFT (秒转毫秒)
        ttft_ms = (self.t_prefill_end - self.t_start) * 1000
        
        # 2. 计算 Decode 阶段步耗时
        total_generated = len(self.token_timestamps)
        if total_generated > 1:
            decode_steps = np.diff(self.token_timestamps) # 计算相邻 Token 间隔
            tpot_ms = np.mean(decode_steps) * 1000
            tpot_std = np.std(decode_steps) * 1000 # 耗时抖动波动
            total_decode_time = self.token_timestamps[-1] - self.t_prefill_end
            tps = (total_generated - 1) / total_decode_time
        else:
            tpot_ms = 0.0
            tpot_std = 0.0
            tps = 0.0
            total_decode_time = 0.0

        total_latency_ms = (self.token_timestamps[-1] - self.t_start) * 1000
        
        report = {
            "prompt_len": self.prompt_len,
            "generated_len": total_generated,
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "tpot_std_ms": round(tpot_std, 2),
            "tps": round(tps, 2),
            "total_latency_sec": round(total_latency_ms / 1000, 3)
        }
        return report

    def print_formatted_report(self, report: dict):
        print(f"\n======== [{self.name}] 性能基准测试报告 ========")
        print(f"  - 输入 Prompt 长度 : {report['prompt_len']} Tokens")
        print(f"  - 生成回答长度     : {report['generated_len']} Tokens")
        print(f"  -----------------------------------------------")
        print(f"  - 首词延迟 (TTFT)  : {report['ttft_ms']} ms")
        print(f"  - 逐词耗时 (TPOT)  : {report['tpot_ms']} ms ± {report['tpot_std_ms']} ms")
        print(f"  - 生成吞吐 (TPS)   : {report['tps']} Tokens/sec")
        print(f"  - 端到端总时延     : {report['total_latency_sec']} s")
        print(f"==================================================")


# --- 模拟推理评估脚本 ---
if __name__ == "__main__":
    profiler = LLMPerformanceProfiler("Llama-3-8B-INT4-Simulator")
    
    # 模拟输入 128 Tokens 的 Prompt
    prompt_len = 128
    generate_tokens_count = 20
    
    profiler.mark_start(prompt_len)
    
    # 模拟 Prefill 耗时 ~150ms
    time.sleep(0.150)
    profiler.mark_prefill_end()
    
    # 模拟 Decode 逐 Token 生成 (每词平均 ~35ms, 略带随机抖动)
    for step in range(generate_tokens_count - 1):
        step_cost = np.random.normal(loc=0.035, scale=0.003)
        time.sleep(max(0.010, step_cost))
        profiler.mark_token()
        
    # 生成性能报告
    report = profiler.generate_report()
    profiler.print_formatted_report(report)
```

---

## 4. 思考与课后练习

### 思考题 1：端侧过热降频 (Thermal Throttling) 的基准测试
在连续推理（如让移动端大模型连续生成 2000 字）时，芯片温度升高会触发 GPU/NPU 降频。
* 请设计一个测试用例：如何利用 `LLMPerformanceProfiler` 绘制出 TPS 随时间推移的**下滑曲线图**？

### 思考题 2：System TPS vs Single-user TPS
在云端服务器中，通过 Batching 可以提高系统的 **System TPS**（总生成 Token / 秒），但会恶化单用户的 **Single-user TPOT**。
* 为什么在手机端侧（Single User 场景），我们几乎总是设置 Batch Size = 1？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **TTFT、TPOT、TPS** 三大核心指标及其物理天花板推算方法，是你作为 AI Edge 工程师对端侧模型性能进行精细量化化评测的基本功。
