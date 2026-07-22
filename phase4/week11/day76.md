# Day 76: 长时间稳定性测试 (Stress Test) 手段

在 **AI Edge 知识图谱** 的 **创生与自我修正图式** 中，交付一个边缘计算产品前的最后一道关卡，是验证其在极端严苛条件下的**长时稳定性（24-Hour Stress Test）**。

今天我们将探究 C++ **AddressSanitizer (ASan)** 自动化内存诊断工具、使用 Android Monkey 进行高并发鲁棒性测试，以及捕获隐藏在 C++ 底层的微小内存泄漏。

---

## 1. 24 小时长时稳定性压测与隐患暴露

许多极其危险的 C++ 缺陷（如野指针、1 字节溢出、文件句柄 FD 泄露），在短时间测试中根本无法显现：

```
运行 5 分钟:  [ 系统运行流畅, 无任何异常显现 ]
运行 2 小时:  [ 累积泄露 50 MB 隐蔽内存, 未达到 OOM 线 ]
运行 12 小时: [ 物理内存耗尽 / 野指针踩中致命地址 -> 突然闪退崩溃! ]
```

```mermaid
graph TD
    TestPipeline["工业级 24 小时稳定性压测流水线"] --> ASanBuild["1. 开启 AddressSanitizer (ASan)<br/>编译 Debug 诊断包 (-fsanitize=address)"]
    ASanBuild --> MonkeyTest["2. Android Monkey 压测<br/>(随机触发 50 万次横竖屏切换/前后台跳转)"]
    MonkeyTest --> StreamInterleave["3. 高频相机制断流/恢复压测<br/>(模拟摄像头反复断线重连)"]
    StreamInterleave --> Report["4. 自动产出 Zero-Leak 零泄漏报告"]
```

---

## 2. AddressSanitizer (ASan) 自动化内存诊断工具

**AddressSanitizer (ASan)** 是由 Google 研发的硬核 C/C++ 内存错误检测器。

### 2.1 CMake 中开启 ASan 编译选项：

在 `CMakeLists.txt` 中添加：

```cmake
# 开启 AddressSanitizer 内存检测
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
set(CMAKE_LINKER_FLAGS "${CMAKE_LINKER_FLAGS} -fsanitize=address")
```

### 2.2 ASan 能 100% 精确捕获的 4 大致命 C++ 漏洞：

1. **Heap-buffer-overflow (堆缓冲区越界写)**：如数组只有 10 个元素，写到了第 11 个元素。
2. **Use-after-free (UAF 释放后使用)**：使用已被 `free` / `delete` 销毁的野指针。
3. **Global-buffer-overflow (全局变量越界)**。
4. **Memory Leaks (内存泄漏)**。

> [!IMPORTANT]
> **ASan 报告的威力**：
> 一旦代码触发上述任一漏洞，ASan 会**立即挂起程序**，并打印出包含精准文件名、精确行号（Line Number）以及完整 C++ 调用栈（Call Stack）的诊断报告！

---

## 3. Android Monkey 自动化压力测试

使用 Android 命令行工具 **Monkey** 模拟用户极度疯狂的随机操作：

```bash
# 对 AI 车辆检测 App 注入 500,000 次随机高频事件 (事件间隔 100ms)
adb shell monkey -p com.example.edge.yolo \
  --throttle 100 \
  --ignore-crashes \
  --ignore-timeouts \
  --monitor-native-crashes \
  -v -v -v 500000 > monkey_stress_test.log
```

---

## 4. 实战演练：模拟 ASan 捕获 Buffer Overflow 崩溃

我们用 Python/C++ 模拟 ASan 捕获堆缓冲区越界写（Heap Buffer Overflow）并输出诊断报告的过程。

```python
class AddressSanitizerSimulator:
    """ 模拟 C++ AddressSanitizer (ASan) 影子内存诊断器 """
    def __init__(self):
        self.shadow_memory = {}

    def allocate_heap(self, address: int, size: int) -> int:
        # 标记 [address, address+size) 为可读写，末尾增加 16 字节红区 (Redzone)
        for a in range(address, address + size):
            self.shadow_memory[a] = "VALID"
        for r in range(address + size, address + size + 16):
            self.shadow_memory[r] = "REDZONE (POISONED)"
        print(f"  [ASan]: 申请堆内存 0x{address:x} (Size: {size} Bytes, 挂载 16b 保护红区)")
        return address

    def write_memory(self, address: int, offset: int, value: int):
        target_addr = address + offset
        status = self.shadow_memory.get(target_addr, "INVALID_UNALLOCATED")
        
        if status == "VALID":
            print(f"  [ASan]: 安全内存写入 0x{target_addr:x} = {value}")
        elif status == "REDZONE (POISONED)":
            print(f"\n=================================================================")
            print(f"== ERROR: AddressSanitizer: Heap-buffer-overflow on address 0x{target_addr:x}")
            print(f"  READ/WRITE of size 1 at 0x{target_addr:x} thread T0")
            print(f"  -> 越界踩中了堆红区 (Redzone)! 触发 C++ 内存防线挂起报警!")
            print(f"=================================================================\n")
            raise MemoryError("ASan Heap Buffer Overflow Guard Triggered!")

if __name__ == "__main__":
    asan = AddressSanitizerSimulator()
    print("=== AddressSanitizer (ASan) 内存越界检测仿真 ===")
    
    ptr = asan.allocate_heap(address=0x7fff0000, size=10) # 申请 10 字节
    
    # 1. 正常索引访问 0 ~ 9
    asan.write_memory(ptr, offset=5, value=42)
    
    # 2. 越界访问第 11 字节 (offset = 10 -> 踩中 Redzone!)
    try:
        asan.write_memory(ptr, offset=10, value=99)
    except MemoryError:
        print("[总结]: ASan 成功在越界发生的第 1 微秒捕获了崩溃位置，防止了静默内存破坏！")
```

---

## 5. 思考与课后练习

### 思考题 1：ASan 的影子内存 (Shadow Memory) 原理
ASan 将每 8 字节的真实内存状态映射到 1 字节的 **Shadow Memory** 中。
* **思考**：为什么开启 ASan 后，App 的 CPU 运行耗时会增加约 $2 \times$，显存开销会增加约 $50\%$？为什么 ASan 只能用于 Debug 调试包而绝对不能编入 Release 生产包？

### 思考题 2：文件句柄泄露 (File Descriptor Leak)
如果 C++ 代码每次推理都 `fopen()` 读取配置但忘记 `fclose()`：
* 如何通过 Linux 命令 `ls -l /proc/self/fd | wc -l` 排查句柄泄露引起的 `Too many open files` 崩溃？

---

> [!NOTE]
> **本节小结**：
> 开启 **AddressSanitizer (ASan)** 消除 C++ 内存越界与野指针，并配合 **Android Monkey 进行 24 小时长时压测**，是打造零崩溃、生产级边缘 AI 产品的最终坚固防线。
