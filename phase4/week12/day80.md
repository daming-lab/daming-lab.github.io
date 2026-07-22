# Day 80: 作品集：录制你的端侧 AI Demo 视频

在 **AI Edge 知识图谱** 的 **创生与自我修正图式** 中，无论是面试大厂还是在 GitHub 上展示开源作品，一段流畅、硬核的 **真机运行 Demo 视频** 是最能打动技术专家与 HR 的杀手锏。

今天我们将学习如何录制包含 **双屏性能 Overlay 监控** 的专业 Demo 视频，并将其压缩为 WebP 动图嵌入 GitHub README.md。

---

## 1. 爆款 Demo 视频的“双屏性能监控 (Performance Overlay)”规范

一段工业级的端侧 AI Demo 视频，绝对不能只是一个简陋的手机画面。它必须采用 **双屏监控布局**：

```
+------------------------------------+------------------------------------+
|                                    |   📊 REAL-TIME PERFORMANCE MONITOR |
|   手机真机画面                     |   - Device : Xiaomi 14 (Cortex-X4) |
|   (CameraX 60 FPS 相机流)          |   - Engine : MNN (Vulkan/NEON)     |
|   - 实时绘制 YOLO 坏点检测框       |   - Frame Rate : 60.0 FPS          |
|   - 打字机流式输出定损报告         |   - Latency    : Inf 8.5ms|Pre 1.5ms|
|                                    |   - Memory     : 440 MB (Zero-Leak) |
|                                    |   - Thermal    : 38.5 °C (Nominal)  |
+------------------------------------+------------------------------------+
```

### 视频的 3 大核心亮点：
1. **真实物理帧率展示**：右上角印有微秒级打点的 FPS 计数器。
2. **飞行模式 (Airplane Mode) 展示**：在视频开头下拉通知栏开启**飞行模式（100% 离线运行）**，直观证明数据未上传云端。
3. **硬件交互触发展示**：演示暗光下 AI 自动开启手机物理手电筒补光的硬核闭环。

---

## 2. 录制与导出工具链

### 2.1 Android 高清无延迟投屏录制：`scrcpy`

使用开源神器 `scrcpy` 将 Android 手机屏幕以 60 FPS 实时投屏到电脑进行录制：

```bash
# 使用 scrcpy 开启 60 FPS 4K 投屏并自动录制 mp4 文件
scrcpy --max-fps 60 --video-bit-rate 16M --record edge_ai_demo.mp4
```

---

### 2.2 转换为超轻量 WebP 动图 (嵌入 GitHub)

使用 `ffmpeg` 将视频转换为体积小（< 3MB）、高画质的 WebP 动图：

```bash
# 将 demo 视频切为高压缩比的 60 FPS WebP 动图
ffmpeg -i edge_ai_demo.mp4 -vf "fps=30,scale=800:-1:flags=lanczos" -vcodec libwebp -lossless 0 -compression_level 6 -q:v 70 -loop 0 demo_preview.webp
```

---

## 3. 实战演练：手写性能 Overlay 绘图打印器

我们用 Python 模拟在图像帧右上角自动绘制高精度性能打点 Overlay 面板的代码。

```python
import numpy as np
import cv2

def draw_performance_overlay(frame_bgr: np.ndarray, fps: float, inf_ms: float, pre_ms: float, ram_mb: float, temp_c: float) -> np.ndarray:
    """ 在相机图像帧右上角绘制专业的性能监控面板 """
    h, w = frame_bgr.shape[:2]
    
    # 1. 绘制半透明黑色背景框
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (w - 380, 10), (w - 10, 180), (0, 0, 0), -1)
    # 混合半透明 alpha = 0.6
    cv2.addWeighted(overlay, 0.6, frame_bgr, 0.4, 0, frame_bgr)
    
    # 2. 绘制文字信息
    green_color = (0, 255, 127)
    white_color = (255, 255, 255)
    
    cv2.putText(frame_bgr, "EDGE AI MONITOR", (w - 360, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, green_color, 2)
    cv2.putText(frame_bgr, f"FPS       : {fps:.1f} FPS", (w - 360, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
    cv2.putText(frame_bgr, f"Inference : {inf_ms:.1f} ms", (w - 360, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
    cv2.putText(frame_bgr, f"Preprocess: {pre_ms:.1f} ms", (w - 360, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
    cv2.putText(frame_bgr, f"Memory    : {ram_mb:.0f} MB | {temp_c:.1f} C", (w - 360, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white_color, 1)
    
    return frame_bgr

if __name__ == "__main__":
    # 模拟一张 1280x720 图像
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # 绘制性能 Overlay
    annotated = draw_performance_overlay(canvas, fps=60.0, inf_ms=8.5, pre_ms=1.5, ram_mb=440, temp_c=38.5)
    
    print("=== 端侧 AI 性能 Overlay 画面渲染成功 ===")
    print(f"输出帧尺寸: {annotated.shape} | 包含了绿色的 'EDGE AI MONITOR' 仪表盘！")
```

---

## 4. 思考与课后练习

### 思考题 1：WebP 与 GIF 的对比
在 GitHub `README.md` 中：
* **思考**：为什么 WebP 格式的色彩还原度与文件体积（2MB vs 15MB）全面碾压传统 GIF？

### 思考题 2：录制视频时的飞行模式展示
在 Demo 视频开头下划通知栏开启飞行模式：
* 说明这一动作给面试官带来的“数据安全感”与“离线计算说服力”。

---

> [!TIP]
> **本节小结**：
> 录制一段带 **实时性能 Overlay 面板** 与 **飞行模式离线证明** 的高清 WebP Demo 视频，是让你的开源作品集在数十份简历中脱颖而出的最强视觉武器。
