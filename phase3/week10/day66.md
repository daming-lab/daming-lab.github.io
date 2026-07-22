# Day 66: 实战：让 AI 控制手机原生硬件

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，端侧 Agent 最吸引人的硬核能力在于：**让 AI 拥有“躯体”，直接控制智能手机的原生硬件（如闪光灯、摄像头、震动马达、TTS 语音播报）**。

今天我们将通过一个真实的工业场景——**“夜间昏暗车库自动开启手机手电筒补光并拍照”**，实现端侧 Agent 驱动原生硬件的完整代码闭环。

---

## 1. AI 驱动原生硬件的完整闭环场景

在真实的车辆现场定损中，夜间光线极度昏暗，YOLOv8 在暗光下的坏点检出置信度大幅滑落。

```mermaid
graph TD
    YOLO_LowLight["1. YOLOv8 检测到图像平均亮度 < 30<br/>且置信度仅有 0.45 (判定为暗光)"] --> AgentDecide["2. 端侧 LLM Agent 做出推理判断:<br/>'环境光线不足, 必须开启补光手电筒'"]
    AgentDecide --> ToolCall["3. Agent 产出 Tool Call:<br/>{name: 'toggle_flashlight', args: {state: 'ON'}}"]
    ToolCall --> NativeHardware["4. JNI / Swift 原生硬件控制器<br/>调用 CameraManager.setTorchMode(true)"]
    NativeHardware --> FlashOn["5. 手机闪光灯常亮补光!"]
    FlashOn --> ReTake["6. 自动触发高清补光拍照并重新识别<br/>(置信度飙升至 0.96!)"]
```

---

## 2. Android 与 iOS 原生手电筒控制 API

### 2.1 Android 原生 Kotlin 实现

```kotlin
import android.hardware.camera2.CameraManager
import android.content.Context

class AndroidHardwareController(private val context: Context) {
    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val cameraId = cameraManager.cameraIdList[0]

    fun toggleFlashlight(enabled: Boolean) {
        try {
            cameraManager.setTorchMode(cameraId, enabled)
            println("[Android Native Hardware]: 手机闪光灯状态切换为: $enabled")
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}
```

### 2.2 iOS 原生 Swift 实现

```swift
import AVFoundation

class iOSHardwareController {
    func toggleFlashlight(enabled: Boolean) {
        guard let device = AVCaptureDevice.default(for: .video), device.hasTorch else { return }
        do {
            try device.lockForConfiguration()
            device.torchMode = enabled ? .on : .off
            device.unlockForConfiguration()
            print("[iOS Native Hardware]: 手机闪光灯状态切换为: \(enabled)")
        } catch {
            print("Failed to toggle torch: \(error)")
        }
    }
}
```

---

## 3. 实战演练：AI 自动硬件调度流水线仿真

我们用 Python 实现模拟当 Agent 检测到图像亮度过低时，自动输出 `toggle_flashlight` 指令并驱动原生硬件控制器的闭环过程。

```python
import time

class NativeHardwareBridgeSimulator:
    """ 模拟 Android / iOS 手机原生硬件控制器 """
    def __init__(self):
        self.flashlight_on = False
        self.photo_taken_count = 0

    def toggle_flashlight(self, state: str) -> dict:
        self.flashlight_on = (state.upper() == "ON")
        print(f"  ⚡ [Native Hardware Bridge]: 手机物理闪光灯硬件指令 -> 状态设置为: {state.upper()}")
        return {"status": "success", "flashlight": state.upper()}

    def capture_high_res_photo(self) -> dict:
        self.photo_taken_count += 1
        print(f"  📸 [Native Hardware Bridge]: 触发相机保存 4K 高清补光照片 #{self.photo_taken_count}")
        return {"status": "success", "photo_id": f"IMG_{self.photo_taken_count:04d}.jpg"}

class EdgeAgentHardwarePipeline:
    """ 端侧 AI 硬件调度流水线 """
    def __init__(self):
        self.hardware = NativeHardwareBridgeSimulator()

    def process_camera_frame_metadata(self, frame_brightness: float, detection_score: float):
        print(f"\n[Camera Frame Event]: 接收到帧元数据 -> 亮度: {frame_brightness:.1f} | YOLO 坏点置信度: {detection_score:.2f}")
        
        # 1. 判断是否需要补光
        if frame_brightness < 40.0 and detection_score < 0.6:
            print("  [Agent Reasoning]: 检测到暗光环境且置信度低 -> 决定调用硬件补光工具！")
            
            # 2. 触发闪光灯
            self.hardware.toggle_flashlight("ON")
            
            # 3. 稍等硬件补光稳定
            time.sleep(0.1)
            
            # 4. 触发高清拍照
            self.hardware.capture_high_res_photo()
            
            # 5. 关闭手电筒
            self.hardware.toggle_flashlight("OFF")
        else:
            print("  [Agent Reasoning]: 光线充足，正常维持 60 FPS 检测。")

if __name__ == "__main__":
    pipeline = EdgeAgentHardwarePipeline()
    
    # 1. 模拟白天光线充足帧
    pipeline.process_camera_frame_metadata(frame_brightness=150.0, detection_score=0.92)
    
    # 2. 模拟夜间车库暗光帧 (触发 AI 控制硬件!)
    pipeline.process_camera_frame_metadata(frame_brightness=25.0, detection_score=0.42)
```

---

## 4. 思考与课后练习

### 思考题 1：硬件控制的主线程安全性
在 Android / iOS 中，控制闪光灯或开启语音播报（TTS）必须在什么线程上执行？
* **思考**：如果 C++ 异步推理线程直接在后台 Child Thread 调用 Android `CameraManager`，为什么会导致 `CalledFromWrongThreadException` 崩溃？

### 思考题 2：多硬件组合 Tool Calling
假设定损完成后，AI 需要同时触发：1. 手机震动提示；2. TTS 语音播报“定损完成”；3. 将定损单保存到相册。
* 设计一个能一次性触发多个本地 Hardware Tool 的 Agent 执行阵列。

---

> [!TIP]
> **本节小结**：
> 掌握 **Native 硬件接口包装** 与 **Agent 硬件调度闭环**，是将端侧 AI 从“虚拟文本”提升为能真正操控手机手电筒、相机与硬件传感器的“具身智能”的精髓。
