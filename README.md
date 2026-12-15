# Face Swap Studio

![CI](actions/workflows/ci.yml/badge.svg)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

本地视频人物识别、编号与指定人物换脸工具。程序会自动识别视频中的人物并编号为 `person_1`、`person_2`……，然后为指定编号上传替换脸，预览并导出保留原音轨的换脸视频。

> **使用边界**：仅处理本人或已获得明确授权的人物素材。不得用于冒充、欺诈、伪造身份或侵犯他人权益。

## 功能

- 自动识别人物并按首次出现顺序编号。
- 多人分别指定不同的替换形象。
- 未配置替换形象的人物保持原样。
- 单帧预览后再导出完整视频。
- 输出保留原视频音轨、分辨率和帧率。
- 自然度增强：肤色/光照匹配、边缘羽化、轻度滤波锐化。
- 跨帧防抖，减少连续画面中的脸部闪烁。
- 换脸失败自动回退原画面，连续失败后停用问题人物。
- 输出“视频识别人物 / 替换形象”对照图和 JSON 报告。
- 支持批量任务和任务级断点续跑。
- 提供 Windows 一键安装、一键启动、命令行和 Gradio 网页界面。

## 运行环境

推荐环境：

- Windows 10/11
- Python 3.11（64 位）
- NVIDIA GPU 与 CUDA，支持时自动使用 GPU
- 至少 8 GB 内存
- 建议预留 3 GB 以上磁盘空间

模型首次安装时自动下载并校验：

- InsightFace `buffalo_l`
- `inswapper_128.onnx`
- 下载约 843 MB，模型目录占用约 1.2 GB

模型由上游项目提供并受其各自许可约束；本仓库不分发模型，使用前请自行核对上游许可。

视频编码使用 `imageio-ffmpeg` 自带的 FFmpeg，不依赖系统 PATH 中的旧版 FFmpeg。

## 快速开始

### 1. 安装

在项目根目录运行：

```powershell
python face_swap_studio\install.py --with-models
```

或者双击：

```text
install_face_swap.bat
```

仅使用 CPU：

```powershell
python face_swap_studio\install.py --cpu --with-models
```

安装脚本会按以下顺序处理依赖：

1. 移除现有 `onnxruntime` / `onnxruntime-gpu`。
2. 安装 GPU 或 CPU 版 ONNX Runtime。
3. 使用 `--no-deps` 安装 InsightFace，避免覆盖 GPU Runtime。
4. 安装 `requirements.txt` 中的其他依赖。
5. 下载并校验模型。

### 2. 启动网页界面

```powershell
python run_face_swap.py web
```

或者双击：

```text
start_face_swap.bat
```

浏览器访问：

```text
http://127.0.0.1:7861
```

网页操作流程：

1. 上传视频。
2. 点击“识别人物并编号”。
3. 查看人物编号总览。
4. 为需要替换的人物上传替换脸。
5. 选择时间点并预览单帧。
6. 确认效果后导出完整视频。

自定义端口：

```powershell
python run_face_swap.py web --port 7862
```

## 替换脸要求

替换脸图片应尽量满足：

- 只有一个人物。
- 正面或接近正面。
- 脸部清晰、无遮挡。
- 光线均匀，不要过度磨皮。
- 写实照片通常比绘画、卡通或过度风格化图片效果更自然。
- JPG、PNG 均可，支持中文路径。

## 命令行工作流

所有命令均在项目根目录执行。

### 1. 识别人物

```powershell
python run_face_swap.py analyze "D:\videos\input.mp4" `
  -o "D:\results\analysis"
```

常用参数：

```powershell
python run_face_swap.py analyze "D:\videos\input.mp4" `
  -o "D:\results\analysis" `
  --max-samples 300
```

分析结果包括：

- `identities.json`：人物编号、出现次数、时间范围和样本路径。
- `contact_sheet.jpg`：人物编号总览。
- `persons\`：每个人物的缩略图。
- `samples\`：每个人物的抽样人脸。

### 2. 编写人物映射

创建 `mapping.json`：

```json
{
  "person_1": "D:/faces/replacement_1.jpg",
  "person_2": "D:/faces/replacement_2.jpg"
}
```

键必须是分析结果中存在的编号。未出现在映射中的人物保持原样。

示例文件：

```text
face_swap_studio\examples\mapping.example.json
```

### 3. 预览单帧

```powershell
python run_face_swap.py preview "D:\videos\input.mp4" `
  --analysis "D:\results\analysis" `
  --map "D:\results\mapping.json" `
  --time 20 `
  -o "D:\results\preview.jpg"
```

输出预览图，并同时生成人物/替换形象对照图和报告。

### 4. 导出完整视频

```powershell
python run_face_swap.py swap "D:\videos\input.mp4" `
  --analysis "D:\results\analysis" `
  --map "D:\results\mapping.json" `
  -o "D:\results\output.mp4"
```

导出速度与质量：

```powershell
python run_face_swap.py swap "D:\videos\input.mp4" `
  --analysis "D:\results\analysis" `
  --map "D:\results\mapping.json" `
  -o "D:\results\output.mp4" `
  --preset fast `
  --crf 20
```

`--preset` 可选 `ultrafast`、`fast`、`medium`、`slow`；数值越小编码越快。`--crf` 越小画质越高、文件越大。

### 5. 单独输出对照图

```powershell
python run_face_swap.py sheet "D:\results\analysis" `
  --map "D:\results\mapping.json" `
  -o "D:\results\mapping_sheet.jpg"
```

## 批量换脸

先为每个视频完成人物分析，再创建任务列表：

```json
[
  {
    "video": "D:/videos/input.mp4",
    "analysis": "D:/results/analysis",
    "map": "D:/results/mapping.json",
    "output": "D:/results/output.mp4",
    "crf": 18,
    "preset": "medium",
    "enhance": true,
    "temporal_weight": 0.18,
    "max_swap_failures": 3
  }
]
```

运行：

```powershell
python run_face_swap.py batch "D:\results\jobs.json" `
  --report "D:\results\batch_report.json"
```

已成功完成且输入、映射和参数未变化的任务会自动跳过。强制重跑：

```powershell
python run_face_swap.py batch "D:\results\jobs.json" `
  --report "D:\results\batch_report.json" `
  --no-resume
```

示例文件：

```text
face_swap_studio\examples\batch.example.json
```

## 主要参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--cpu` | 关闭 | 强制使用 CPU |
| `--basic` | 关闭 | 关闭自然度增强 |
| `--temporal-weight` | `0.18` | 跨帧防抖权重，`0` 为关闭 |
| `--max-swap-failures` | `3` | 连续失败多少次后停用该人物 |
| `--match-threshold` | `0.38` | 分析阶段身份匹配阈值 |
| `--merge-threshold` | `0.44` | 同一人物碎片合并阈值 |
| `--swap-threshold` | `0.34` | 换脸阶段身份匹配阈值 |
| `--model-dir` | `face_swap_studio/models` | 模型目录 |

阈值越高越严格，越容易把同一人物拆成多个编号；阈值越低越宽松，越容易把相似人物合并。修改阈值后应重新分析视频。

## 长视频建议

- 人物分析默认抽样，不会逐帧处理完整视频。
- 超过 10000 帧时使用跳转采样，降低分析耗时。
- 先用短片段确认人物编号和替换效果，再导出完整视频。
- 2K/60fps 视频的完整导出耗时较长，可先转为 1080p 或 720p 副本。
- 弹幕、头像贴纸、观众小脸可能产生误检；应结合人物总览选择稳定人物，不必替换所有识别条目。
- 批量任务适合多视频处理，单个失败不会中断后续任务。

## 输出与容错

导出完成后会返回或显示：

- 实际替换的人物编号。
- 失败换脸次数。
- 回退帧数量。
- 人脸检测异常次数。
- 被停用的人物编号。
- 人物/替换形象对照图及 JSON 报告。

单次检测或换脸异常时保留原始画面，不会让整片导出中断。

## 常见问题

### 找不到 CUDA 或只使用 CPU

确认已安装 NVIDIA 驱动，并使用默认 GPU 安装方式：

```powershell
python face_swap_studio\install.py --with-models
```

不要在 GPU 环境中直接执行 `pip install insightface`，否则可能覆盖 `onnxruntime-gpu`。

### 提示模型不存在

单独下载并校验模型：

```powershell
python run_face_swap.py download
```

### 中文路径无法读取

程序已使用 Unicode 安全的图片读写方式，并支持中文视频路径。若仍失败，检查路径是否包含无法访问的设备名或权限是否不足。

### 同一人物被拆成多个编号

先查看人物总览。画面角度、遮挡或低清晰度可能导致拆分，可适当提高 `--match-threshold` 后重新分析。

### 弹幕或头像被识别为人物

这是复杂直播画面中的常见误检。只在映射中配置总览图里确认过的稳定人物即可。

### 换脸边缘不自然

- 使用清晰的写实正面照片。
- 保持自然度增强开启。
- 避免使用带文字、贴纸或强滤镜的替换图。
- 先预览多个时间点，再导出完整视频。

## 项目结构

```text
run_face_swap.py                 统一命令行入口
install_face_swap.bat            一键安装依赖和模型
start_face_swap.bat              一键启动网页界面
face_swap_studio\
  cli.py                         命令行
  webapp.py                      Gradio 网页界面
  pipeline.py                    分析、预览、导出、批量和对照图
  engine.py                      人脸检测、换脸和自然度增强
  identity.py                    人物聚类与编号
  download_models.py             模型下载与校验
  install.py                     依赖安装
  build_release.py               轻量发行包构建
  requirements.txt               Python 依赖
  examples\                      映射与批量任务示例
  models\README.txt              模型目录说明
docs\ARCHITECTURE.md             架构与模块职责
tests\                           轻量自动化测试
.github\                         CI、Issue 和 Pull Request 模板
```

## 开发与测试

轻量测试只依赖 Python 标准库和 `requests`，不会加载模型：

```powershell
python -m pip install requests
python -m unittest discover -s tests -v
python -m compileall -q run_face_swap.py face_swap_studio tests
```

完整视频集成测试需要先安装依赖和模型，并准备获得授权的测试素材。测试视频、人脸图片、运行输出和模型不会提交到仓库。

## 构建发行包

```powershell
python face_swap_studio\build_release.py
```

构建结果位于 `dist\`，包含：

- Windows x64 轻量源码发行包。
- `RELEASE_MANIFEST.json` 文件大小与 SHA256 清单。
- 与 ZIP 同名的 `.zip.sha256` 校验文件。

GitHub Actions 会在 `main` 分支和 Pull Request 上运行测试、编译检查并构建发行包。

## 文档

- [架构说明](docs/ARCHITECTURE.md)
- [贡献指南](CONTRIBUTING.md)
- [安全政策](SECURITY.md)
- [更新日志](CHANGELOG.md)

## 许可证

本项目源代码使用 [MIT License](LICENSE)。第三方依赖、InsightFace 和 INSwapper 模型不因本项目许可证而改变其原有许可。

## 验证情况

当前版本已完成以下验证：

- 11 个自动化回归用例：多人换脸、部分换脸、中文路径、切镜编号、异常输入、跨帧防抖、失败回退、对照图和批量续跑。
- 6 秒及 60 秒多人视频全量替换。
- 约 114 分钟长视频抽样分析与 60 秒片段导出。
- 7 分 52 秒真实直播录屏的稳定人物替换。

集成验证由维护者在本地完成；仓库和发行包不包含测试视频、测试输出、真实人脸素材和模型文件。
