# 架构说明

## 总体流程

```text
输入视频
   │
   ├─ OpenCV 读取与长视频抽样
   │
   ├─ InsightFace buffalo_l 检测、关键点与特征提取
   │
   ├─ IdentityBook 聚类、合并碎片并生成 person_N
   │
   ├─ 人物总览、样本图与 identities.json
   │
   ├─ mapping.json 指定人物与替换脸
   │
   ├─ 单帧预览 / 全视频导出
   │
   ├─ INSwapper 128 换脸
   │
   ├─ 肤色光照匹配、羽化融合、跨帧防抖
   │
   └─ FFmpeg H.264 编码并复用原音轨
```

## 模块职责

| 模块 | 职责 |
|---|---|
| `run_face_swap.py` | 统一启动入口，不承载业务逻辑 |
| `face_swap_studio/cli.py` | 参数解析、映射读取、命令分发和进度输出 |
| `face_swap_studio/webapp.py` | Gradio 本地网页界面 |
| `face_swap_studio/pipeline.py` | 视频探测、抽样分析、预览、整片导出、批量任务和对照图 |
| `face_swap_studio/engine.py` | InsightFace/ONNX Runtime 封装、换脸与自然度增强 |
| `face_swap_studio/identity.py` | 人脸向量归一化、相似度、身份聚类、编号和标注 |
| `face_swap_studio/download_models.py` | 模型下载、大小与 SHA256 校验 |
| `face_swap_studio/install.py` | GPU/CPU Runtime 与项目依赖安装 |
| `face_swap_studio/build_release.py` | 构建轻量发行包、清单和校验值 |

## 身份编号

分析阶段从视频抽样帧中提取人脸特征。`IdentityBook` 使用余弦相似度判断新观测是否属于已有身份；当相似度不足时创建新编号。碎片合并用于处理同一人物因角度、清晰度或遮挡被拆成多个簇的情况。

身份编号只表示分析结果中的稳定标识，不等同于真实身份认证。复杂直播画面中的头像、弹幕、贴纸或小脸可能形成误检，因此导出前应通过人物总览人工确认。

## 换脸与容错

导出阶段只处理映射中明确配置的人物。每个人物独立维护连续失败计数和跨帧缓存：

1. 检测目标人物并验证身份相似度。
2. 使用替换脸执行换脸。
3. 对结果做 LAB 色彩匹配、椭圆羽化和轻度锐化。
4. 与上一帧结果加权混合，降低闪烁。
5. 检测或换脸异常时回退原画面。
6. 连续失败达到阈值后停用该人物，避免整片中断。

## 视频输出

视频帧通过裸 BGR 管道交给 `imageio-ffmpeg` 提供的 FFmpeg，编码为 H.264。导出结束后复用输入视频音轨，并验证输出帧数与音轨是否存在。

## 模型边界

仓库和轻量发行包均不包含模型。首次安装通过 `download_models.py` 下载并校验 InsightFace `buffalo_l` 与 `inswapper_128.onnx`。模型许可归上游项目所有，使用者应单独核对。
