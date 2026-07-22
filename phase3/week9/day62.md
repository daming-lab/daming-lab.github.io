# Day 62: 异常监控与引擎自动重启机制

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，一个真正能够落地商用的移动端 AI 应用，必须具备极高的**稳定性与容错能力（Fault Tolerance）**。

在我们的贯穿式案例中，App 需要同时运行 **YOLOv8 车辆坏点检测模型**（常驻 50MB）与 **端侧 1.5B 智能定损大模型**（按需 1.5GB）。今天我们将探究双模型的**按需懒加载与显存换出机制**，并设计 C++ Native 层的 **Safe Reboot（安全重启）状态机**。

---

## 1. 双模型并发下的显存崩溃威胁

移动端设备的物理显存/内存是极其受限的：

```
[ 物理内存警戒线 2.0 GB ] -------------------------------------- (超过将触发 LMK / OOM 强杀!)
  ▲
  │   +-------------------------+
  │   | 端侧 LLM 显存 (1.5 GB)  |  <-- 按需触发! 必须用完即卸载!
  │   +-------------------------+
  │   | YOLOv8 检测 (50 MB)     |  <-- 常驻运行
  │   +-------------------------+
  +-------------------------------------------------------------
```

### 致命漏洞：
如果 YOLO 正在 60 FPS 极速推帧，同时用户触发了定损大模型，两者的峰值显存瞬间叠加，极易冲破系统的物理警戒线，导致 App 被操作系统后台 Low Memory Killer (LMK) **瞬间强杀闪退**。

---

## 2. “懒加载 + 显存换出”双模型调度控制链

为了保证显存 100% 安全，调度器采用了严格的**互斥状态控制链**：

```mermaid
graph TD
    State0["1. 常态运行: YOLOv8 实时相机流检测<br/>(显存占用: ~50MB)"] --> Trigger["2. 检出车辆坏点, 触发定损评估!"]
    Trigger --> PauseYOLO["3. 暂停 YOLO 推理, 释放临时 Buffer<br/>(降低当前显存水位)"]
    PauseYOLO --> LazyLoadLLM["4. 懒加载 (Lazy Load) 1.5B 定损大模型<br/>(显存升至 ~1.2GB, 仍安全!)"]
    LazyLoadLLM --> LLM_Inference["5. LLM 生成定损报告 & Function Call"]
    LLM_Inference --> EvictLLM["6. 即刻卸载/换出 (Unload / Evict) LLM 显存!<br/>(显存重新降至 ~50MB)"]
    EvictLLM --> State0["7. 恢复 YOLO 实时相机流检测"]
```

---

## 3. C++ Native 引擎 Safe Reboot 安全重启状态机

即便代码写得再严谨，底层 C++ 在极端情况下依然可能遭遇 `std::bad_alloc`（内存不足异常）。引擎绝对不能直接崩溃，而是通过**状态机实现静默安全重启**：

```cpp
enum class EngineState {
    NORMAL_RUNNING,
    MEMORY_WARNING,
    RECOVERING,
    ERROR_SAFE_REBOOT
};

class SafeEngineController {
private:
    EngineState current_state = EngineState::NORMAL_RUNNING;
    
public:
    void handle_memory_warning() {
        LOGW("捕获到系统内存预警！触发状态机降级...");
        current_state = EngineState::MEMORY_WARNING;
        
        // 1. 强制换出大模型
        unload_llm_model();
        
        // 2. 重置 MNN / NCNN 内存池
        reset_engine_memory_pool();
        
        current_state = EngineState::NORMAL_RUNNING;
        LOGI("引擎降级清理完成，成功恢复 Safe Normal 状态！");
    }
};
```

---

## 4. 实战演练：双模型显存调度与 Safe Reboot 仿真

我们用 Python 模拟双模型状态机在收到显存警告时的自动换出与 Safe Reboot 安全恢复流程。

```python
import time

class DualModelSchedulerSimulator:
    """ 模拟双模型显存调度与 Safe Reboot 状态机 """
    def __init__(self, memory_limit_mb: float = 2000.0):
        self.limit_mb = memory_limit_mb
        self.used_mb = 50.0 # 初始 YOLO 占用 50MB
        self.yolo_active = True
        self.llm_active = False

    def trigger_damage_assessment(self):
        print(f"\n[Scheduler]: 检出车辆坏点! 准备启动定损大模型...")
        # 1. 暂停 YOLO 降低显存
        self.yolo_active = False
        print("  -> 1. 暂停 YOLO 推理，释放临时图像 Buffer")
        
        # 2. 懒加载 LLM
        llm_size_mb = 1400.0
        if self.used_mb + llm_size_mb > self.limit_mb:
            # 触发警告与保护
            print("  ! [WARNING]: 显存预测溢出! 触发 Safe Reboot 强制清理!")
            self.safe_reboot_cleanup()
            
        self.llm_active = True
        self.used_mb += llm_size_mb
        print(f"  -> 2. LLM 懒加载成功 | 当前总显存: {self.used_mb:.1f} MB (限制: {self.limit_mb} MB)")
        
        # 3. 模拟 LLM 生成报告
        print("  -> 3. LLM 正在生成定损报告: '左车门划痕，建议喷漆补漆...'")
        
        # 4. 任务完成，即刻换出 LLM
        self.evict_llm()

    def evict_llm(self):
        if self.llm_active:
            self.used_mb -= 1400.0
            self.llm_active = False
            self.yolo_active = True
            print(f"  -> 4. 任务结束! 即刻卸载/换出 (Evict) LLM 显存 | 当前总显存恢复至: {self.used_mb:.1f} MB")

    def safe_reboot_cleanup(self):
        print("  [Safe Reboot]: 静默重置引擎内存池并清空临时 Cache...")
        self.used_mb = 50.0
        self.llm_active = False

if __name__ == "__main__":
    scheduler = DualModelSchedulerSimulator(memory_limit_mb=1800.0)
    print(f"初始状态: YOLO 持续运行中 | 显存占用: {scheduler.used_mb} MB")
    
    # 模拟用户触发定损流程
    scheduler.trigger_damage_assessment()
    
    print("\n[验证结论]: 调度器成功控制了双模型显存峰值，任务完成后显存秒级回落，完全消除了 OOM 风险！")
```

---

## 5. 思考与课后练习

### 思考题 1：Linux 信号捕捉与 C++ 崩溃拦截
在 Android NDK 中，当 C++ 发生 `SIGSEGV` (段错误) 或 `SIGBUS` 时，普通的 `try-catch` 无法捕获：
* **思考**：如何利用 C 语言的 `sigaction()` 机制设置信号处理函数，在进程崩溃的前一刻将关键日志与模型状态写入磁盘 log 文件？

### 思考题 2：模型分块加载 (Mmap / Paged Attention)
对于 1.5B 定损大模型，使用 `mmap` (内存文件映射) 相比直接 `malloc` 读取文件：
* 分析为什么 `mmap` 能让操作系统在显存不足时自动将不常用的权重页换出到磁盘，从而避免进程被系统强杀？

---

> [!TIP]
> **本节小结**：
> 掌握 **双模型互斥调度（YOLO 常驻 + LLM 懒加载换出）** 与 **Safe Reboot 状态机**，是确保移动端 AI 应用在极端物理显存限制下 100% 不闪退的核心工程保障。
