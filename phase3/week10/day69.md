# Day 69: 隐私与合规：Local-Only 模式下的数据围栏

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，端侧 AI 相比云端 AI 的核心竞争壁垒除了低延迟与无网可用外，最决定性的一点就是——**100% 的 Local-Only 本地隐私数据合规**。

今天我们将探究 **Local-Only 数据围栏架构**、车牌/人脸敏感信息的本地实时脱敏打码，以及使用 **AES-256 内存加密防护** 保护移动端模型权重资产。

---

## 1. Local-Only 离线数据围栏架构

在车辆定损场景中，用户拍摄的相机帧包含**车牌号码、人脸面部信息以及车主 GPS 地理位置**。根据《个人信息保护法 (PIPL)》与 GDPR 规范，这些数据严禁未经许可上传至云端服务器。

```mermaid
graph TD
    subgraph MobileDevice["移动端物理安全沙箱 (Local Sandbox - 零网络依赖)"]
        Camera["相机流 (包含车牌/人脸)"] --> YOLO_Det["YOLOv8 端侧检测<br/>(100% 本地芯片运行)"]
        YOLO_Det --> AutoMask["自动敏感区域脱敏<br/>(车牌/人脸 高斯模糊遮罩)"]
        AutoMask --> EdgeLLM["端侧 1.5B LLM Agent<br/>(100% 本地内存推理)"]
        EdgeLLM --> LocalDB["AES-256 加密本地数据库<br/>(存储在 App 独立沙箱)"]
    end

    CloudServer["外部云端服务器 (Internet)"] -.->|物理隔离 / 零数据传输!| MobileDevice
```

---

## 2. 移动端模型权重资产的 AES-256 本地加密

商用 AI App 的模型权重（如精心训练的 YOLO 坏点检测权重）是公司的核心知识产权。如果直接将 `.bin` 或 `.mnn` 文件打包在 APK 中，极易被逆向解包窃取。

### 防护方案：AES-256-GCM 内存解密流

```
[ 加密的磁盘权重 yolo.enc ] 
          │
          ▼  (读取到 C++ 内存 Buffer)
[ Android Keystore / iOS Keychain 提取安全 Key ]
          │
          ▼  (C++ 原生 AES-256 解密 - 0 磁盘落地!)
[ 解密后的明文 C++ 内存 Buffer ] 
          │
          ▼  (推入 MNN/NCNN 从 Memory 加载)
[ 引擎初始化完成! (解密内存立即擦除 memset_s) ]
```

> [!IMPORTANT]
> **物理安全准则**：
> 解密后的模型数据**绝对不能写入磁盘临时文件**！必须直接将内存指针传入 `Interpreter::createFromBuffer(const void* buffer)` 从内存加载，加载完成后调用 `memset_s` 清空解密临时 Buffer。

---

## 3. 实战演练：手写模型内存加密与解密加载流程

我们用 Python 模拟 AES-256 格式的模型解密与内存缓冲区加载过程。

```python
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
import os

class ModelEncryptionManager:
    """ 模拟端侧模型 AES-256-GCM 内存加解密管理器 """
    
    @staticmethod
    def encrypt_model_file(raw_bytes: bytes, key: bytes) -> tuple:
        """ 离线打包阶段: 加密模型二进制 """
        iv = os.urandom(12) # 96-bit IV
        encryptor = Cipher(
            algorithms.AES(key),
            modes.GCM(iv),
            backend=default_backend()
        ).encryptor()
        
        ciphertext = encryptor.update(raw_bytes) + encryptor.finalize()
        return ciphertext, iv, encryptor.tag

    @staticmethod
    def decrypt_to_memory_buffer(ciphertext: bytes, key: bytes, iv: bytes, tag: bytes) -> bytes:
        """ 移动端 C++ 运行阶段: 从内存无落地解密 """
        decryptor = Cipher(
            algorithms.AES(key),
            modes.GCM(iv, tag),
            backend=default_backend()
        ).decryptor()
        
        decrypted_buffer = decryptor.update(ciphertext) + decryptor.finalize()
        print("  [Native Security]: 模型在 C++ 堆内存中无落地解密成功！")
        return decrypted_buffer

if __name__ == "__main__":
    # 1. 模拟原始模型 weights
    dummy_weights = b"MNN_MODEL_WEIGHTS_BINARY_DATA_DUMMY_123456789"
    # 2. 从 系统 KeyChain / Keystore 获取 256 位密钥
    secret_key = os.urandom(32)
    
    print("=== 端侧模型资产 AES-256 内存加密加载测试 ===")
    
    # 打包阶段: 加密保存
    ciphertext, iv, tag = ModelEncryptionManager.encrypt_model_file(dummy_weights, secret_key)
    print(f"1. 模型已加密, 密文大小: {len(ciphertext)} 字节 (无法被逆向提取!)")
    
    # 移动端启动阶段: 内存解密
    mem_buffer = ModelEncryptionManager.decrypt_to_memory_buffer(ciphertext, secret_key, iv, tag)
    print(f"2. 内存 Buffer 加载验证: 还原得到 {len(mem_buffer)} 字节模型流 (数据一致: {mem_buffer == dummy_weights})")
```

---

## 4. 思考与课后练习

### 思考题 1：Android Manifest 零网络权限宣言
在追求纯 Local-Only 隐私合规的定损 App 中：
* **思考**：如果我们在 Android `AndroidManifest.xml` 中**完全移除 `<uses-permission android:name="android.permission.INTERNET" />` 权限**，如何从操作系统层面向用户与监管机构提供 100% 物理离线的数据安全承诺？

### 思考题 2：车牌与人脸自动打码遮罩 (Masking)
在 C++ 前处理流程中，当 YOLO 识别出车牌框 `[x1, y1, x2, y2]` 时：
* 如何调用 OpenCV `cv::GaussianBlur` 对该 ROI 区域进行实时高斯模糊打码，再写入离线定损报告 PDF？

---

> [!TIP]
> **本节小结**：
> 掌握 **Local-Only 数据沙箱隔离** 与 **AES-256-GCM 内存安全解密**，是在工业界守护端侧模型资产、满足极严苛隐私合规（GDPR/PIPL）的技术铁壁。
