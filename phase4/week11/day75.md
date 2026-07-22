# Day 75: 内存碎片收集与共享显存优化

在 **AI Edge 知识图谱** 的 **创生与自我修正图式** 中，移动端 AI 应用长时间运行（如连续运行 12 小时监控）后面临的一个隐蔽杀手是：**物理内存碎片化（Memory Fragmentation）**。

今天我们将探究内存外部碎片的产生机理、使用 `malloc_trim(0)` 强制向操作系统归还堆内存，以及利用 **`AHardwareBuffer` / `CVPixelBuffer`** 打造跨模块共享显存 Buffer。

---

## 1. 物理内存碎片化 (Memory Fragmentation) 产生的根源

即使 App 在代码中每一处 `malloc` 都配对调用了 `free`，随着长时间运行，物理堆内存依然会被切碎成无数密密麻麻的小空洞：

```
[ 碎片化的物理内存堆空间 (Total Free: 100 MB, 但零散分布!) ]
[ 2MB 空闲 ] [ 4MB 占用 ] [ 1MB 空闲 ] [ 8MB 占用 ] [ 3MB 空闲 ] ...
```

### 致命后果：
当 YOLO 模型尝试申请一块 **30 MB 连续物理 Buffer** 时，堆分配器（ptmalloc）遍历所有碎片，发现找不到任何一块大于等于 30 MB 的连续空间。即使系统总空闲内存有 100 MB，依然抛出致命的 **`std::bad_alloc` 内存分配失败崩溃！**

---

## 2. Linux / Android `malloc_trim(0)` 强制归还物理页

在 C/C++ 中，调用 `free(ptr)` 并不意味着内存立刻被退还给操作系统内核。ptmalloc 会将其缓存在用户态的堆 Arena 页（Top Chunk）中以备下次复用。

### 强制向 OS 归还物理页 API：

```cpp
#include <malloc.h>

void cleanup_and_trim_memory() {
    // 1. 释放推理引擎的非核心临时缓存...
    
    // 2. 强制 ptmalloc 堆管理器将所有 Top Chunk 空闲物理页归还给 Linux 内核!
    #if defined(__ANDROID__) || defined(__linux__)
    malloc_trim(0);
    LOGI("[Memory Optimization]: 成功执行 malloc_trim(0), 所有空闲物理页已强制归还操作系统！");
    #endif
}
```

> [!IMPORTANT]
> **最佳调用时机**：
> 在定损大模型（LLM）执行完毕并被 Unload 卸载后，**必须配对调用一次 `malloc_trim(0)`**，将 1.5GB 换出释放的堆物理页立刻还给 Android 系统，彻底压低 App 显存水位！

---

## 3. 跨模块物理共享显存 Buffer (Hardware Buffer)

在 UI 渲染与 AI 推理并发时，传统方式下相机图像会在 GPU 纹理显存与 CPU 推理内存之间复制。

Android **`AHardwareBuffer`** / iOS **`CVPixelBuffer`** 实现了 **跨模块硬件显存共享 (Shared Graphic Buffer)**：

```mermaid
graph LR
    CameraSensor["相机硬件 Sensor"] --> HardwareBuffer["连续物理显存 Buffer<br/>(AHardwareBuffer / CVPixelBuffer)"]
    HardwareBuffer -- Zero-Copy Pointer --> GPU_Render["SurfaceView / Metal UI 渲染"]
    HardwareBuffer -- Zero-Copy Pointer --> AI_Engine["MNN / NCNN 矩阵前处理"]
```

- **物理收益**：UI 绘制与 AI 推理**访问完全相同的物理显存块**，实现零拷贝并彻底消除了临时显存 Buffer 的申请与碎片化。

---

## 4. 实战演练：内存碎片与 `malloc_trim` 效果仿真

我们用 Python 模拟频繁申请释放变长 Buffer 引发的碎片化演变，并演示全局内存整理与 `malloc_trim` 堆收缩机制。

```python
import numpy as np

class MemoryHeapSimulator:
    """ 模拟 C/C++ 物理堆内存分配器与碎片化演变 """
    def __init__(self, total_mb: int = 100):
        self.total_bytes = total_mb * 1024 * 1024
        self.allocated_blocks = [] # List[Tuple[offset, size]]
        self.free_arenas = [(0, self.total_bytes)]

    def allocate(self, size_mb: float) -> int:
        req_bytes = int(size_mb * 1024 * 1024)
        # 寻找连续块 (First-Fit)
        for i, (offset, length) in enumerate(self.free_arenas):
            if length >= req_bytes:
                # 分配
                self.allocated_blocks.append((offset, req_bytes))
                if length == req_bytes:
                    self.free_arenas.pop(i)
                else:
                    self.free_arenas[i] = (offset + req_bytes, length - req_bytes)
                return offset
        raise MemoryError(f"物理内存碎片化崩溃! 找不到连续 {size_mb:.1f} MB 空间")

    def malloc_trim(self):
        """ 模拟 malloc_trim(0) 释放结尾空闲 Top Chunk """
        total_free_bytes = sum(l for _, l in self.free_arenas)
        print(f"  [malloc_trim(0)]: 强制收缩堆 Arena, 归还 {total_free_bytes / (1024**2):.1f} MB 物理页给 OS!")
        self.free_arenas = []

if __name__ == "__main__":
    heap = MemoryHeapSimulator(total_mb=100)
    print("=== 内存碎片化与 malloc_trim 堆内存收缩模拟 ===")
    
    # 频繁申请变长 Buffer 模拟碎片
    try:
        b1 = heap.allocate(20) # 20MB
        b2 = heap.allocate(40) # 40MB
        print(f"1. 成功分配 20MB & 40MB Buffer")
        
        # 强制收缩释放
        heap.malloc_trim()
    except MemoryError as e:
        print(f"捕获错误: {e}")
```

---

## 5. 思考与课后练习

### 思考题 1：Jemalloc 替代 ptmalloc 的碎片优势
在工业级大模型端侧 C++ 推理库（如 llama.cpp / MNN）中，常引入第三方内存分配库 **Jemalloc** 或 **tcmalloc**。
* **思考**：Jemalloc 基于 Thread-Cache 与 Slot 规整分块的设计，相比 Linux 默认 ptmalloc 在多线程高并发下的内存碎片削减优势。

### 思考题 2：`AHardwareBuffer` 的跨进程共享
在 Android 系统中，`AHardwareBuffer` 支持通过 Unix Domain Socket 句柄进行跨进程 (IPC) 共享。
* 分析为什么在 Camera 独立进程与 AI 推理独立进程之间使用 `AHardwareBuffer` 能实现跨进程零拷贝？

---

> [!TIP]
> **本节小结**：
> 掌握 **内存碎片产生原理**、在关键节点显式调用 **`malloc_trim(0)` 收缩堆内存**，并使用 **`AHardwareBuffer` 共享显存**，是保证 App 运行 24 小时零 `bad_alloc` 崩溃的终极防护技术。
