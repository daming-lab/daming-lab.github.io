# Day 74: 热管理与降频 (Throttling) 应对方案

在 **AI Edge 知识图谱** 的 **创生与自我修正图式** 中，移动端设备（智能手机）属于**无风扇被动散热（Passive Cooling）** 系统。当 AI 相机流持续高负荷推帧时，芯片温度很快会飙升至物理红线，触发操作系统的 **Thermal Throttling（热降频）**。

今天我们将探究 DVFS 动态调频机制、监测 Android / iOS 的系统热状态 API，并设计 **Dynamic Frame Pacing（动态帧率调节）降温自愈状态机**。

---

## 1. 物理热降频 (Thermal Throttling) 的毁灭性影响

当 CPU / GPU 芯片温度超过 45°C 时，手机硬件保护机制（Thermal Daemon）会自动干预（DVFS - 动态电压与频率调节）：

```
[ 芯片温度飙升至 50°C ]
         │
         ▼ (操作系统 Thermal Daemon 强制干预)
[ DVFS 强行压低频率: CPU 3.4GHz -> 1.2GHz ] ---> [ 关停超大核 Prime Core ]
         │
         ▼
[ 推理帧率崩盘: 从 60 FPS 骤降至 10 FPS 极其卡顿! ]
```

```mermaid
graph TD
    Nominal["1. THERMAL_NOMINAL (正常 < 38°C)<br/>运行 60 FPS 满帧检测"] --> Fair["2. THERMAL_FAIR (轻微发热 40°C)<br/>动态降频至 30 FPS"]
    Fair --> Serious["3. THERMAL_SERIOUS (严重发热 45°C)<br/>降频至 15 FPS + 开启光流跟踪"]
    Serious --> Critical["4. THERMAL_CRITICAL (极热危险 > 50°C)<br/>暂停 AI 推理, 强制散热保护!"]
```

---

## 2. 跨平台热状态监听 API

为了在降频发生前主动降温，我们需要监听系统的 Thermal 广播：

### 2.1 Android (API 29+ Android 10) 热状态监听

```java
PowerManager powerManager = (PowerManager) getSystemService(Context.POWER_SERVICE);
powerManager.addThermalStatusListener(new PowerManager.OnThermalStatusChangedListener() {
    @Override
    public void onThermalStatusChanged(int status) {
        switch (status) {
            case PowerManager.THERMAL_STATUS_NONE:
                setInferenceFPS(60); // 正常 60 FPS
                break;
            case PowerManager.THERMAL_STATUS_MODERATE:
                setInferenceFPS(30); // 降频至 30 FPS
                break;
            case PowerManager.THERMAL_STATUS_SEVERE:
                setInferenceFPS(15); // 降频至 15 FPS
                break;
            case PowerManager.THERMAL_STATUS_CRITICAL:
                pauseAIInference();  // 暂停推理主动散热!
                break;
        }
    }
});
```

---

### 2.2 iOS (`ProcessInfo.thermalState`) 热状态监听

```swift
// 监听 iOS 系统 Thermal State 广播
NotificationCenter.default.addObserver(
    forName: ProcessInfo.thermalStateDidChangeNotification, 
    object: nil, 
    queue: .main
) { _ in
    let state = ProcessInfo.processInfo.thermalState
    switch state {
    case .nominal:
        self.fpsPacing = 60
    case .fair:
        self.fpsPacing = 30
    case .serious:
        self.fpsPacing = 15
    case .critical:
        self.pauseAIInferenceEngine() // 强制散热保护!
    @unknown default:
        break
    }
}
```

---

## 3. Dynamic Frame Pacing（动态帧率调节）降温策略

```cpp
// C++ 引擎内部的动态帧率控制器 (Frame Pacer)
class DynamicFramePacer {
private:
    int target_fps = 60;
    int frame_counter = 0;

public:
    void set_target_fps(int fps) {
        this->target_fps = fps;
    }

    bool should_process_current_frame() {
        frame_counter++;
        if (target_fps == 60) return true; // 全量处理
        if (target_fps == 30) return (frame_counter % 2 == 0); // 隔帧跳过 (省电 50%!)
        if (target_fps == 15) return (frame_counter % 4 == 0); // 跳 3 帧处理 1 帧 (省电 75%!)
        return false;
    }
};
```

> [!TIP]
> **跳帧与插帧复用收益**：
> 当系统进入 `THERMAL_FAIR` (30 FPS) 状态时，隔帧跳过的帧直接复用上一帧的 YOLO 坏点 Bounding Box 坐标（搭配 KCF / 光流跟踪）。**计算量瞬间砍掉 50%，芯片温度在 30 秒内显著回落！**

---

## 4. 实战演练：动态降频自愈状态机仿真

我们用 Python 模拟芯片温度逐渐升高时，热管理状态机自动调节帧率与跳帧策略以实现芯片降温的自愈过程。

```python
import time

class ThermalSelfHealingSimulator:
    """ 模拟芯片 Thermal 降温自愈状态机 """
    def __init__(self):
        self.temperature_c = 35.0 # 初始 35°C
        self.target_fps = 60
        self.state_name = "NOMINAL"

    def update_temperature(self, temp: float):
        self.temperature_c = temp
        # 1. 评估 Thermal 状态
        if temp < 39.0:
            self.state_name = "NOMINAL"
            self.target_fps = 60
        elif temp < 44.0:
            self.state_name = "FAIR (轻微发热)"
            self.target_fps = 30
        elif temp < 48.0:
            self.state_name = "SERIOUS (严重发热)"
            self.target_fps = 15
        else:
            self.state_name = "CRITICAL (极热危险)"
            self.target_fps = 0

    def print_status(self):
        skip_str = f"隔 {60//self.target_fps - 1} 帧跳帧" if self.target_fps in [15, 30] else ("全量推帧" if self.target_fps==60 else "暂停推理")
        print(f"  [Thermal Monitor]: 当前温度: {self.temperature_c:.1f}°C | 状态: {self.state_name:20s} | 策略: 目标 {self.target_fps:2d} FPS ({skip_str})")

if __name__ == "__main__":
    sim = ThermalSelfHealingSimulator()
    print("=== 热管理 Thermal 降频与 Dynamic FPS 降温仿真 ===")
    
    # 模拟温度升高的全过程
    temp_profile = [35.0, 38.5, 41.2, 45.5, 49.0, 42.0, 36.5]
    
    for t in temp_profile:
        sim.update_temperature(t)
        sim.print_status()
        time.sleep(0.05)
```

---

## 5. 思考与课后练习

### 思考题 1：光流法 (Optical Flow) 替代 YOLO 推理
在 15 FPS 降频模式下，中间跳过的 3 帧使用基于 CPU 极轻量的 Lucas-Kanade (LK) 光流法跟踪坏点框：
* **思考**：光流法跟踪 1 帧仅需 0.3ms，相比运行一次 YOLO 8.5ms，计算量减少了多少倍？

### 思考题 2：电池发热与 CPU 发热的区别
在手机中，`Battery Temperature` 与 `CPU Thermal Zone` 是两个不同的传感器。
* 分析当用户一边充电一边运行 AI 应用时，电池发热叠加 CPU 发热导致热降频提前触发的保护机制。

---

> [!IMPORTANT]
> **本节小结**：
> 建立 **Thermal 状态监听** 机制，并结合 **Dynamic Frame Pacing 隔帧跳频** 与框跟踪，是在持续相机流检测中防止手机掉帧崩盘、实现系统自愈的硬核手段。
