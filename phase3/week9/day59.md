# Day 59: 多维张量预处理 (Image2Tensor)

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，从移动端相机获取的原始图像帧（如 YUV420 NV21/NV12 格式）必须经过严格的 **Image2Tensor 预处理 Pipeline**，才能转换为神经网络（如 YOLOv8）所要求的 $[1, 3, 640, 640]$ RGB Tensor。

今天我们将探究 **Letterbox 保持宽高比填充算法**，并掌握利用 **ARM NEON SIMD** 实现毫秒级预处理加速的核心技术。

---

## 1. 预处理 Pipeline 完整物理链路

相机原始帧变为引擎输入的 4 步演变：

```mermaid
graph TD
    RawFrame["1. 相机原始帧 (YUV420 / NV21 / NV12)<br/>分辨率: 1920 x 1080"] --> YUV2RGB["2. 颜色空间转换 (YUV -> RGB)<br/>(ARM NEON 矢量加速)"]
    YUV2RGB --> Letterbox["3. 几何变换: Letterbox 算法<br/>(保持宽高比缩放至 640x640 + 补灰色 114)"]
    Letterbox --> NormLayout["4. 归一化与 Layout 转换<br/>(HWC -> NCHW / NC4HW4, X/255.0)"]
    NormLayout --> EngineTensor["5. MNN / NCNN Tensor<br/>(直接推入引擎前向计算)"]
```

---

## 2. Letterbox 算法的几何数学推导

如果直接将 $1920 \times 1080$ 的长方形图像物理拉伸为 $640 \times 640$ 的正方形，图像中的车辆会发生严重的变形失真，导致 YOLO 目标检测准确度骤降。

**Letterbox 算法** 采用**保持原始宽高比等比例缩放**，并在四周填充灰色 padding（像素值 `114`）：

```
+------------------------------------+          +----------------------+
|                                    |          |  Gray Padding (top)  |
|      原图 (1920 x 1080)            |  ----->  | +------------------+ |
|                                    |          | | 等比例图像 (640)  | |
+------------------------------------+          | +------------------+ |
                                                | Gray Padding (bottom)|
                                                +----------------------+
                                                    (640 x 640 目标)
```

### 数学计算公式：

1. **缩放比例 (Scale Ratio)**：
   $$r = \min \left( \frac{H_{\text{target}}}{H_0}, \; \frac{W_{\text{target}}}{W_0} \right)$$

2. **未填充真实缩放尺寸 (Unpadded Dimensions)**：
   $$W_{\text{unpad}} = \text{round}(W_0 \times r), \quad H_{\text{unpad}} = \text{round}(H_0 \times r)$$

3. **Padding 偏移量 (Offsets)**：
   $$dw = \frac{W_{\text{target}} - W_{\text{unpad}}}{2}, \quad dh = \frac{H_{\text{target}} - H_{\text{unpad}}}{2}$$

---

## 3. 预处理物理开销与 ARM NEON SIMD 加速

在移动端 1080P 相机帧下：
- **纯 C++ 标量双重循环** 执行 YUV $\to$ RGB + Resize 需要耗时 **15 ~ 20 ms**（单预处理就将 60 FPS 拖慢至 30 FPS）。
- **ARM NEON SIMD 矢量化**（利用 `vld1q_u8`, `vcvtq_f32_u32` 并行处理 16 个像素）可将耗时压缩至 **1.5 ms**（**10 倍以上加速！**）。

---

## 4. 实战演练：手写完整的 Letterbox 预处理代码

我们用 Python/NumPy 完整实现包含 Letterbox 缩放、灰色 `114` 填充及 NCHW 归一化的 `Image2Tensor` Pipeline。

```python
import numpy as np

def letterbox_image2tensor(img_rgb: np.ndarray, target_shape=(640, 640), color=(114, 114, 114)):
    """
    img_rgb: 输入 RGB 图像, Shape: [H0, W0, 3]
    target_shape: (H_target, W_target)
    返回: (tensor_nchw, ratio, (dw, dh))
    """
    h0, w0 = img_rgb.shape[:2]
    h_target, w_target = target_shape
    
    # 1. 计算等比例缩放因子 r
    r = min(h_target / h0, w_target / w0)
    w_unpad = int(round(w0 * r))
    h_unpad = int(round(h0 * r))
    
    # 2. 计算 dw, dh padding
    dw = (w_target - w_unpad) / 2.0
    dh = (h_target - h_unpad) / 2.0
    
    dw_int = int(round(dw - 0.1))
    dh_int = int(round(dh - 0.1))
    
    # 3. 图像缩放 (模拟 Bilinear Resize)
    # 在真实 C++ 中使用 OpenCV cv::resize 或 NCNN::Mat::from_pixels_resize
    import cv2
    img_resized = cv2.resize(img_rgb, (w_unpad, h_unpad), interpolation=cv2.INTER_LINEAR)
    
    # 4. 补齐灰色 Padding 边界 (114, 114, 114)
    canvas = np.full((h_target, w_target, 3), color, dtype=np.uint8)
    canvas[dh_int : dh_int + h_unpad, dw_int : dw_int + w_unpad] = img_resized
    
    # 5. HWC -> NCHW & 归一化 (X / 255.0)
    # [640, 640, 3] -> [3, 640, 640]
    img_nchw = canvas.transpose((2, 0, 1)).astype(np.float32) / 255.0
    # 扩充 Batch 维 -> [1, 3, 640, 640]
    tensor_nchw = np.expand_dims(img_nchw, axis=0)
    
    return tensor_nchw, r, (dw_int, dh_int)

if __name__ == "__main__":
    np.random.seed(42)
    # 模拟相机原始 RGB 图像 1920x1080
    dummy_camera_frame = np.random.randint(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    
    tensor, ratio, (pad_w, pad_h) = letterbox_image2tensor(dummy_camera_frame, target_shape=(640, 640))
    
    print("=== Letterbox Image2Tensor 预处理 Pipeline 验证 ===")
    print(f"原图分辨率   : 1920 x 1080")
    print(f"目标 Tensor  : {tensor.shape} (Dtype: {tensor.dtype})")
    print(f"等比例缩放因子: r = {ratio:.4f}")
    print(f"Padding 偏移量: Top/Bottom Pad = {pad_h} px, Left/Right Pad = {pad_w} px")
    print(f"数值范畴     : Min={tensor.min():.2f}, Max={tensor.max():.2f}")
```

---

## 5. 思考与课后练习

### 思考题 1：检测框逆转换 (Coordinate Un-letterbox)
当 YOLOv8 推理在 $[1, 3, 640, 640]$ 的 Tensor 上输出检测框 $[x_1', y_1', x_2', y_2']$ 时：
* **思考**：如何利用保存的 `ratio` 和 `(pad_w, pad_h)` 逆推还原出检测框在原图 $1920 \times 1080$ 上真实正确的物理坐标？

### 思考题 2：YUV 到 RGB 的算子内置
在 MNN 和 NCNN 中，引擎提供了直接从 YUV (NV21) 格式一步转为 `MNN::Tensor` 或 `ncnn::Mat` 的 API（如 `ncnn::Mat::from_pixels_resize`）。
* 分析相比先在 C++ 用 OpenCV 转 RGB 再推给引擎，直接用引擎内置预取能够减少几次显存/内存写回？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **Letterbox 保持宽高比填充算法** 与 **ARM NEON 预处理加速**，是保障 YOLO 检测框位置精准且相机流达到 60 FPS 的关键环节。
