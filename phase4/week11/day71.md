# Day 71: Android Systrace 与性能打点分析

在 **AI Edge 知识图谱（基于认知图式）** 的 **创生与自我修正图式 (Generative & Self-Correction Schema)** 中，完成了端侧 YOLO 检测与 LLM 定损 Agent 的功能集成后，我们需要对系统的物理运行效率进行最严苛的**性能剖析（Performance Profiling）**。

今天我们将学习如何利用 Android **Perfetto / Systrace** 进行微秒级打点分析，剖析 16.6ms 帧预算（60 FPS）下的每个耗时环节。

---

## 1. 16.6ms 帧预算与全链路耗时拆解

为了在 Android 手机上保持流畅的 60 FPS 相机流预览，留给每一帧处理的**物理时间上限为 16.6 毫秒**：

$$\text{Frame Budget} = \frac{1000\text{ ms}}{60\text{ FPS}} = 16.66\text{ ms}$$

### 相机流全链路 5 大阶段耗时拆解：

```mermaid
gantt
    title 单帧 16.6ms 物理预算分布 (Budget Allocation)
    dateFormat  ss.SS
    axisFormat %S.%L ms

    section 耗时阶段
    1. CameraX 帧回调       :active, p1, 00.00, 01.50ms
    2. Image2Tensor 预处理  :crit,   p2, 01.50, 03.50ms
    3. MNN / NCNN 推理      :active, p3, 03.50, 11.50ms
    4. NMS 后处理 & 坐标转换 :active, p4, 11.50, 13.50ms
    5. SurfaceView 框绘制    :active, p5, 13.50, 16.00ms
```

- **阶段 2 (预处理)**：若未做 NEON SIMD 优化，耗时可能高达 15ms，直接打爆 16.6ms 预算！
- **阶段 3 (推理)**：目标控制在 8 ~ 10ms 内部。

---

## 2. ATrace 原生 C++ 打点 API 接入

在 Android NDK C++ 代码中，使用 `<android/trace.h>` 可以在 Perfetto / Systrace 时间轴视图中绘制自定义的耗时色块：

```cpp
#include <android/trace.h>

void process_frame_with_trace(uint8_t* frame_ptr, int w, int h) {
    // 1. 开始打点区域: Image2Tensor Preprocess
    ATrace_beginSection("AI_Preprocess_Letterbox_NEON");
    image2tensor_letterbox_neon(frame_ptr, w, h);
    ATrace_endSection(); // 结束打点

    // 2. 开始打点区域: MNN Inference
    ATrace_beginSection("AI_MNN_YOLO_Inference");
    mnn_session->run();
    ATrace_endSection();

    // 3. 开始打点区域: NMS Postprocess
    ATrace_beginSection("AI_Postprocess_NMS");
    nms_cpu(boxes, scores);
    ATrace_endSection();
}
```

---

## 3. 使用 Perfetto 抓取与分析性能 Trace

### 抓取 Trace 的命令行指令：

```bash
# 使用 adb 抓取 5 秒钟的 AI 应用打点 Trace
adb shell perfetto \
  -c - --txt \
  -o /data/misc/perfetto-traces/trace.perfetto-trace <<EOF
buffers: { size_kb: 65536 }
data_sources: {
    config {
        name: "atrace"
        atrace_config {
            app_metadata_tags: "com.example.edge.yolo"
            atrace_categories: "freq"
            atrace_categories: "sched"
            atrace_categories: "idle"
        }
    }
}
duration_ms: 5000
EOF

# 将 Trace 文件拉取到电脑
adb pull /data/misc/perfetto-traces/trace.perfetto-trace ./
```

在浏览器打开 `ui.perfetto.dev` 载入 `trace.perfetto-trace`，即可像放大镜一样观察 C++ 每一个函数占用的微秒数！

---

## 4. 实战演练：手写 C++ 高精度 RAII 打点计时器

我们用 Python/C++ 实现基于 RAII（Resource Acquisition Is Initialization）模式的高精度打点计时器，自动打印各阶段耗时。

```python
import time

class ScopeProfiler:
    """ 模拟 C++ RAII 自动打点计时器 """
    def __init__(self, section_name: str):
        self.section_name = section_name
        self.start_time = 0

    def __enter__(self):
        self.start_time = time.perf_counter_ns()
        print(f"  [ATrace Begin]: ---> 进入 [{self.section_name}]")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_us = (time.perf_counter_ns() - self.start_time) / 1000.0
        print(f"  [ATrace End  ]: <--- 离开 [{self.section_name}] | 物理耗时: {elapsed_us:.2f} μs ({elapsed_us/1000.0:.2f} ms)")

if __name__ == "__main__":
    print("=== Android 性能打点全链路分析演练 ===")
    
    # 模拟单帧耗时拆解测试
    with ScopeProfiler("Full_Camera_Frame_Pipeline"):
        
        # 1. 预处理
        with ScopeProfiler("1_Image2Tensor_NEON"):
            time.sleep(0.0018) # 模拟 1.8ms
            
        # 2. 推理
        with ScopeProfiler("2_MNN_YOLOv8_Inference"):
            time.sleep(0.0085) # 模拟 8.5ms
            
        # 3. 后处理 NMS
        with ScopeProfiler("3_NMS_Postprocess"):
            time.sleep(0.0012) # 模拟 1.2ms

    print("\n[总结]: 帧全链路总耗时 ~11.5ms < 16.6ms 帧预算，可轻松跑满 60 FPS！")
```

---

## 5. 思考与课后练习

### 思考题 1：NMS (非极大值抑制) 的耗时抖动
在空旷无坏点场景下，NMS 耗时只有 0.2ms；当镜头对准密集缺陷时，NMS 耗时可能暴涨至 10ms。
* **思考**：为什么候选框数量较多时，朴素 $O(N^2)$ NMS 算子会导致耗时剧烈抖动？如何利用 QuickSort 提前过滤 Top-K 低置信度框解决？

### 思考题 2：Systrace 中的 JNI 跨语言开销
在 Perfetto 时间轴中，如果看到 `JNI_Bridge_Call` 包含了巨大的 Blank 缝隙。
* 结合 Day 57 的知识：如何排查是发生了 JNI 数组拷贝还是发生了 JVM 垃圾回收停顿？

---

> [!TIP]
> **本节小结**：
> 掌握 **`ATrace` 打点 API** 与 **Perfetto 时间轴分析**，是准确定位 16.6ms 帧预算瓶颈、指导 C++ 代码性能调优的核心抓手。
