# Day 73: 功耗分析：如何量化 AI 推理的耗电量

在 **AI Edge 知识图谱** 的 **创生与自我修正图式** 中，移动端 AI 的性能评估绝不仅仅包含“延迟 (Latency) 与 FPS”，**电池功耗（Power Consumption）与能效比（TOPS/W）** 是决定产品能否在手机上长效运行的生存指标。

今天我们将学习物理功耗与电池能量的计算公式，量化 CPU、GPU 与 NPU 的能效比差异，并使用 **Battery Historian** 评估 AI 应用的电量消耗。

---

## 1. 物理功耗与电池能量计算公式

在移动设备中，物理电量与功耗的计算遵循基本的物理学定律：

### 1. 瞬时功耗 (Instantaneous Power)：
$$P (\text{Watts}) = U (\text{Volts}) \times I (\text{Amperes})$$

### 2. 累积耗电能量 (Energy Consumption)：
$$E (\text{mWh}) = P (\text{mW}) \times t (\text{Hours})$$

### 智能手机电池基准：
标准 Android 手机电池规格：$4500\text{ mAh} \times 3.85\text{ V} \approx \mathbf{17325\text{ mWh} (17.3\text{ Wh})}$。

```mermaid
graph LR
    ScenarioA["场景 A: CPU 纯软解推理<br/>功耗 P = 4.5 W"] --> BatteryA["续航时间: 17.3 / 4.5 ≈ 3.8 小时<br/>(手机剧烈烫手, 耗电极快!)"]
    ScenarioB["场景 B: NPU (ANE / Hexagon) 硬件加速<br/>功耗 P = 0.8 W"] --> BatteryB["续航时间: 17.3 / 0.8 ≈ 21.6 小时<br/>(零发热, 极致省电!)"]
```

---

## 2. 异构计算单元能效比 (TOPS/W) 对比

不同的物理硬件在执行相同的兆次浮点运算（TFLOPS）时，消耗的电能存在数量级的差异：

| 硬件计算单元 | 典型功耗 (Watts) | 能效比 (TOPS / Watt) | 能耗特性分析 |
| :--- | :---: | :---: | :--- |
| **ARM CPU (NEON)** | 3.5 ~ 5.0 W | 0.5 ~ 1.0 TOPS/W | 通用性最高，但标量/矢量流水线发热巨大，能效比差 |
| **Mobile GPU (Adreno/Metal)** | 2.0 ~ 3.5 W | 3.0 ~ 5.0 TOPS/W | 大规模并行计算良好，但显存 DRAM 搬运能耗高 |
| **Dedicated NPU (ANE/Hexagon)** | **0.5 ~ 1.2 W** | **15.0 ~ 38.0 TOPS/W** | **专用脉动阵列 + 片上 SRAM，能效比提升 20 倍以上！** |

> [!NOTE]
> **DRAM 访存能耗黑洞**：
> 在物理微架构中，**从 DRAM 主存读取 1 字节数据消耗的电能，是做一次 8-bit 加法运算的 200 倍以上！** 这再次印证了 Phase 2 模型量化（减少 75% 带宽）对省电的决定性意义。

---

## 3. Google Battery Historian 功耗 Profiling

Google 官方提供了 **Battery Historian** 分析工具，用于可视化手机在运行 AI 相机流时的耗电曲线：

### 抓取 Battery Trace 命令行：

```bash
# 1. 重置电量统计
adb shell dumpsys batterystats --reset

# 2. 运行 AI 车辆检测应用 10 分钟...

# 3. 导出全量电量报告
adb shell dumpsys batterystats > batterystats.txt

# 4. 生成可视化 HTML 分析图表
python bugreport-parser.py batterystats.txt > battery_report.html
```

在生成的 `battery_report.html` 中，可以清晰地观察到：
- **`CPU running` 唤醒锁时间**。
- **`App Power Use` 归属当前 AI 应用的毫安时 (mAh) 消耗**。

---

## 4. 实战演练：AI 推理续航与功耗评估仿真

我们用 Python 编写一个电池续航时间预测器，评估不同硬件 Backend（CPU vs NPU）以及是否开启 INT4 量化对手机续航时间的巨大影响。

```python
class BatteryLifeSimulator:
    """ 手机电池续航与功耗计算器 """
    def __init__(self, battery_capacity_mah: float = 4500.0, voltage_v: float = 3.85):
        # 计算总能量 (mWh)
        self.total_energy_mwh = battery_capacity_mah * voltage_v

    def estimate_runtime(self, backend_type: str, is_quantized: bool) -> dict:
        # 基础系统背景功耗 (屏幕 + 相机传感器): 1.2 W
        base_power_w = 1.2
        
        # 异构 Backend 推理额外功耗 (W)
        if backend_type == "CPU_NEON":
            ai_power_w = 3.8
        elif backend_type == "GPU_METAL":
            ai_power_w = 2.2
        elif backend_type == "NPU_ANE":
            ai_power_w = 0.6
        else:
            ai_power_w = 3.0
            
        # 量化节省带宽能耗 (减少约 30% 功耗)
        if is_quantized:
            ai_power_w *= 0.7
            
        total_power_w = base_power_w + ai_power_w
        total_power_mw = total_power_w * 1000.0
        
        # 续航时间 (Hours)
        hours = self.total_energy_mwh / total_power_mw
        
        return {
            "backend": backend_type,
            "quantized": is_quantized,
            "total_power_w": round(total_power_w, 2),
            "estimated_hours": round(hours, 2)
        }

if __name__ == "__main__":
    simulator = BatteryLifeSimulator(battery_capacity_mah=4500, voltage_v=3.85)
    
    print("=== AI 相机流持续运行 电池续航预测报告 ===")
    
    configs = [
        ("CPU_NEON", False), # CPU 未量化
        ("CPU_NEON", True),  # CPU INT8 量化
        ("GPU_METAL", True), # GPU INT8 量化
        ("NPU_ANE", True)    # NPU INT8 量化 (最强组合!)
    ]
    
    for backend, quant in configs:
        res = simulator.estimate_runtime(backend, quant)
        quant_str = "INT8/INT4 量化" if quant else "FP32 浮点"
        print(f"模式: [{res['backend']:10s} | {quant_str:10s}] -> 总功耗: {res['total_power_w']:4.2f} W | 预测续航: {res['estimated_hours']:5.2f} 小时")
```

---

## 5. 思考与课后练习

### 思考题 1：休眠交错 (Sleep Interleaving) 节电策略
在 YOLO 实时检测中，如果将“每秒不间断检测 60 帧”改为“每 3 帧检测 1 帧，其余 2 帧复用追踪框”：
* **思考**：计算这样能减少多大比例的 CPU/GPU 功耗？为什么适度休眠可以让 CPU 进入低功耗 C-state 状态？

### 思考题 2：屏幕亮度的功耗占比
在进行 AI 功耗 Profiling 时，为什么必须固定手机屏幕亮度（如设置为 50% 恒定），否则屏幕亮度的波动会彻底干扰电量测试结果？

---

> [!IMPORTANT]
> **本节小结**：
> 了解 **NPU 的 TOPS/W 能效比优势**（比 CPU 省电 10 倍以上），并结合模型量化减少 DRAM 访存能耗，是保证 AI 手机应用长久运行不崩溃、不烫手的核心功底。
