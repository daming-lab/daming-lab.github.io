# Day 61: 多线程调度与 CPU 亲和性设置

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，针对 Android 与移动端设备上的 CPU 推理加速，除了编写 ARM NEON SIMD 指令外，**操作系统线程调度与 CPU 绑核** 是决定推理帧率稳定性的关键工程技术。

今天我们将探究移动端 **ARM DynamIQ 大小核异构架构**，并掌握使用 **`sched_setaffinity` 亲和性绑核** 与 **OpenMP 线程池调优** 的技术。

---

## 1. 移动端 ARM DynamIQ 大小核异构架构

不同于桌面端 CPU 的同构核心，现代智能手机 SoC（如高通骁龙 8 Gen 3 / 联发科天玑 9300）采用了高度异构的 **DynamIQ 大小核三丛集架构**：

```
[ ARM SoC 芯片 8 核心结构 ]
  ├── 1x 超大核 (Prime Core - Cortex-X4 @ 3.4 GHz, L2 2MB)    <-- 最适合推理!
  ├── 5x 大核   (Performance Core - Cortex-A720 @ 3.0 GHz)   <-- 主力算力!
  └── 2x 小核   (Efficiency Core - Cortex-A520 @ 2.0 GHz)    <-- 功耗低, 算力极差!
```

---

## 2. 线程频繁漂移的性能陷阱与绑核策略

在默认情况下，Android Linux 内核调度器（CFS）为了省电，可能会将正在运行的 AI 推理线程从“超大核”**随机漂移调度到“小核”**上运行。

### 线程漂移的毁灭性后果：
1. **L1/L2 Cache 瞬间失效**：大核上的 Cache Line 无法在小核上复用，重新拉取 DRAM 数据产生巨大延迟。
2. **木桶短板效应 (Straggler Effect)**：在 OpenMP 多线程并行循环中，最快的大核必须挂起停顿等待最慢的小核完成其分到的任务！

```mermaid
graph TD
    subgraph DefaultScheduling["1. 默认系统调度 (线程随机漂移 - 卡顿!)"]
        Task1["Thread 0 (大核 7)"]
        Task2["Thread 1 (随机漂移至小核 0!)"] --> Straggler["大核被强行挂起, 耗时取决于最慢的小核!"]
    end

    subgraph AffinityScheduling["2. CPU 亲和性绑核 (sched_setaffinity - 极速!)"]
        SetAffinity["设置 cpu_set_t 掩码 (仅允许 CPU 4,5,6,7)"]
        SetAffinity --> ThreadLock["所有 OpenMP 线程 100% 锁死在 ARM 大核与超大核!"]
    end
```

---

## 3. C++ 原生 CPU 亲和性绑核 (`sched_setaffinity`) 实现

在 Linux / Android C++ 环境中，使用 `<sched.h>` 设置线程亲和性：

```cpp
#include <sched.h>
#include <pthread.h>
#include <unistd.h>

void bind_thread_to_big_cores() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    
    // 假定 CPU 4, 5, 6 为大核，CPU 7 为超大核
    CPU_SET(4, &mask);
    CPU_SET(5, &mask);
    CPU_SET(6, &mask);
    CPU_SET(7, &mask);
    
    pid_t tid = gettid();
    // 强制将当前线程绑死在大核丛集中
    if (sched_setaffinity(tid, sizeof(mask), &mask) != 0) {
        LOGE("CPU 绑核 failure!");
    } else {
        LOGI("成功将 AI 推理线程锁死在 ARM 超大核与大核 (CPU 4-7)！");
    }
}
```

### 3.1 OpenMP 黄金线程数规则：

在设置 MNN / NCNN 的线程数 `set_num_threads` 时：
$$\text{Best Thread Count} = \text{物理超大核数量} + \text{物理大核数量}$$

> [!IMPORTANT]
> **切记**：在 8 核芯片上（包含 4 个小核），**线程数绝对不能填 8**！填 **4**（仅大核）的实际推理速度反而比填 8 快 2 倍以上！

---

## 4. 实战演练：CPU 绑核掩码计算仿真

我们用 Python 模拟 Linux `cpu_set_t` 位图掩码的生成过程，并计算 8 核架构下的物理大核绑定掩码。

```python
class CPUAffinitySimulator:
    """ 模拟 Linux sched_setaffinity 亲和性位图掩码 """
    def __init__(self, total_cores: int = 8):
        self.total_cores = total_cores
        self.mask_bits = 0

    def set_core(self, core_id: int):
        if 0 <= core_id < self.total_cores:
            self.mask_bits |= (1 << core_id)

    def get_hex_mask(self) -> str:
        return f"0x{self.mask_bits:02X}"

    def print_status(self):
        print(f"=== ARM CPU 绑核位图掩码 (Mask: {self.get_hex_mask()}) ===")
        for i in range(self.total_cores):
            is_enabled = bool(self.mask_bits & (1 << i))
            core_type = "小核 (Little)" if i < 4 else ("大核 (Big)" if i < 7 else "超大核 (Prime)")
            status = " [ENABLED] 允许运行" if is_enabled else " [DISABLED] 屏蔽"
            print(f"  - Core #{i} ({core_type:14s}): {status}")

if __name__ == "__main__":
    affinity = CPUAffinitySimulator(total_cores=8)
    
    # 锁死在大核 (4,5,6) 与超大核 (7)
    for core in [4, 5, 6, 7]:
        affinity.set_core(core)
        
    affinity.print_status()
```

---

## 5. 思考与课后练习

### 思考题 1：iOS 平台的 QoS (Quality of Service) 线程绑定
iOS 系统出于安全原因禁止了 `sched_setaffinity` 接口。
* **思考**：在 Swift / ObjC++ 中，如何通过 `pthread_set_qos_class_np` 将线程 QoS 等级提升为 `QOS_CLASS_USER_INTERACTIVE` 间接通知 iOS 调度器将其提升至大核？

### 思考题 2：热降频 (Thermal Throttling) 应对
如果长期将 4 个 CPU 大核拉满 100% 运行，手机会在 2 分钟内剧烈发热并触发硬件级强行降频。
* 在持续实时相机流检测中，如何通过**动态帧率限制（Frame Pacing / 动态降频至 30 FPS）**平衡流畅度与发热？

---

> [!TIP]
> **本节小结**：
> 掌握 **ARM 大小核特性**、使用 **`sched_setaffinity` 锁死大核**，并遵守“黄金大核线程数”法则，是消灭移动端 AI 推理掉帧卡顿的硬核手段。
