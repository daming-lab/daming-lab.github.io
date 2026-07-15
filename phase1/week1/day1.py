import numpy as np
import sys

# 1. 创建 NumPy 数组 (通常是连续内存)
print("--- NumPy 数组 (Continuous Memory) ---")
L = np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float64)
start_addr = L.ctypes.data 

print(f"NumPy 数组对象大小 (sys.getsizeof): {sys.getsizeof(L)} bytes")
print(f"NumPy 单个元素大小 (L.itemsize): {L.itemsize} bytes\n")

for i in range(len(L)):
    # 真实内存地址 = 起始地址 + 索引 * 每个元素大小
    real_addr = start_addr + i * L.itemsize
    # id() 获取的是 NumPy 临时生成的 Python 包装对象的地址
    temp_obj_id = id(L[i])
    print(f"L[{i}] -> 真实内核地址: {real_addr}, id() 看到的地址: {temp_obj_id}")

# 2. 创建 Python 列表 (存储的是对象的引用/指针)
print("\n--- Python 列表 (Array of References) ---")
l = [1.1, 2.2, 3.3, 4.4]

import ctypes
# 获取 PyListObject 的结构（这里通过 id(l) 获取列表对象的地址）
# 在 CPython 中，列表对象内部有一个 ob_item 指针，指向真正的指针数组
list_addr = id(l)
# 通过 ctypes 直接读取列表内部的指针数组地址
items_addr = (ctypes.c_void_p * len(l)).from_address(
    ctypes.cast(list_addr, ctypes.POINTER(ctypes.c_void_p))[3] # indexing to ob_item
)

print(f"Python 列表对象 (List Container) 的地址: {list_addr}")
print(f"列表内部指针数组 (Pointer Array) 的起始地址: {ctypes.addressof(items_addr)}")

for i in range(len(l)):
    slot_addr = ctypes.addressof(items_addr) + i * ctypes.sizeof(ctypes.c_void_p)
    pointer_value = items_addr[i]
    real_obj_id = id(l[i])
    print(f"槽位 l[{i}] 的地址: {slot_addr} -> 存储的指针值: {pointer_value} (指向对象地址: {real_obj_id})")


# 3. 形状演示
print("\n--- 其他属性 ---")
print(f"NumPy 数组形状: {np.ones((4,3,2)).shape}")