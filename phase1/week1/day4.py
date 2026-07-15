import numpy as np
import time
import psutil
import matplotlib.pyplot as plt
import os
import threading


def multiply(a:list[list[int]],b:list[list[int]]) -> list[list[int]]:
    c = [[0 for _ in range(len(b[0]))] for _ in range(len(a))]
    for i in range(len(a)):
        for j in range(len(b[0])):
            c[i][j] = sum(a[i][k] * b[k][j] for k in range(len(b)))
    return c

a = [[1,2,3],[4,5,6]]   
b = [[1,2],[4,5],[7,8]]

print(multiply(a,b))



def run_benchmark(n_list):
    times = []
    cpu_usages = []
    
    for n in n_list:
        print(f"正在测试 N={n}...")
        
        # 构造随机矩阵 (List 形式)
        import random
        a = [[random.random() for _ in range(n)] for _ in range(n)]
        b = [[random.random() for _ in range(n)] for _ in range(n)]
        
        # 记录开始时间
        start_time = time.perf_counter()
        
        # 执行运算
        multiply(a, b)
        
        # 记录耗时
        duration = time.perf_counter() - start_time
        times.append(duration)
        
        # 记录当前进程的 CPU 占用 (1s 内的平均值)
        # 注意：对于短时间的计算，建议在任务开始前后获取
        cpu_usage = psutil.Process().cpu_percent(interval=0.1) 
        cpu_usages.append(cpu_usage)
        
        print(f"  耗时: {duration:.4f}s, CPU 占用: {cpu_usage}%")
    return n_list, times, cpu_usages
# 执行测试
n_values = [100, 200, 500]
ns, ts, cpus = run_benchmark(n_values)
# 3. 绘图
plt.figure(figsize=(12, 5))
# 子图 1: 耗时曲线 (时间 vs 规模)
plt.subplot(1, 2, 1)
plt.plot(ns, ts, marker='o', color='b', label='Execution Time')
plt.title('Time Complexity $O(N^3)$')
plt.xlabel('Matrix Size (N)')
plt.ylabel('Time (seconds)')
plt.grid(True)
# 子图 2: CPU 占用情况
plt.subplot(1, 2, 2)
plt.bar([str(n) for n in ns], cpus, color='orange')
plt.title('CPU Usage during Calculation')
plt.xlabel('Matrix Size (N)')
plt.ylabel('CPU Usage (%)')
plt.tight_layout()
plt.show()

# class CPUMonitor(threading.Thread):
#     def __init__(self, interval=0.1):
#         super().__init__()
#         self.interval = interval
#         self.cpu_samples = []
#         self.timestamps = []
#         self.running = True
#         self.start_time = time.time()
#     def run(self):
#         # 预热一下 psutil
#         psutil.cpu_percent(interval=None)
#         while self.running:
#             # 记录当前 CPU 占用和相对时间
#             usage = psutil.cpu_percent(interval=None)
#             self.cpu_samples.append(usage)
#             self.timestamps.append(time.time() - self.start_time)
#             time.sleep(self.interval)
#     def stop(self):
#         self.running = False
# # 3. 运行测试流程
# def run_dynamic_test(n=400):
#     print(f"🚀 开始测试 N={n} 的动态 CPU 曲线...")
    
#     # 模拟矩阵
#     import random
#     a = [[random.random() for _ in range(n)] for _ in range(n)]
#     b = [[random.random() for _ in range(n)] for _ in range(n)]
    
#     # 启动后台监控线程
#     monitor = CPUMonitor(interval=0.05) # 每 0.05s 采样一次
#     monitor.start()
    
#     # 主线程执行计算
#     start_calc = time.time()
#     multiply(a, b)
#     end_calc = time.time()
    
#     # 停止监控
#     monitor.stop()
#     monitor.join()
    
#     print(f"✅ 计算完成！总耗时: {end_calc - start_calc:.2f} 秒")
    
#     # 4. 绘图显示动态曲线
#     plt.figure(figsize=(10, 5))
#     plt.plot(monitor.timestamps, monitor.cpu_samples, color='#FF5733', linewidth=2)
#     plt.fill_between(monitor.timestamps, monitor.cpu_samples, alpha=0.3, color='#FFC300')
    
#     plt.axvline(x=0, color='g', linestyle='--', label='Start')
#     plt.axvline(x=end_calc - start_calc, color='r', linestyle='--', label='End')
    
#     plt.title(f'Dynamic CPU Usage (Matrix Multiplication N={n})', fontsize=14)
#     plt.xlabel('Time (seconds)', fontsize=12)
#     plt.ylabel('CPU Usage (%)', fontsize=12)
#     plt.ylim(0, 100)
#     plt.legend()
#     plt.grid(True, linestyle=':', alpha=0.6)
#     plt.show()
# if __name__ == "__main__":
#     # N=400 在大多数电脑上大约跑 5~10 秒，足够观察到波峰
#     run_dynamic_test(n=500)