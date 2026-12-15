# 贡献指南

感谢参与 Face Swap Studio。

## 使用边界

本项目只允许处理本人或已获得明确授权的人物素材。贡献者不得提交用于冒充、欺诈、伪造身份、骚扰或侵犯他人权益的功能、示例或素材。

## 开始开发

1. Fork 仓库并创建功能分支。
2. 使用 Python 3.11 创建独立环境。
3. 运行 `python face_swap_studio\install.py --with-models` 安装完整依赖和模型。
4. 修改代码后运行轻量测试：

```powershell
python -m unittest discover -s tests -v
python -m compileall -q run_face_swap.py face_swap_studio tests
```

仅修改命令行、文档或发行脚本时，可以只安装 `requests` 后运行轻量测试；完整视频测试需要模型和测试素材。

## 提交规范

- 保持改动聚焦，一个 Pull Request 只解决一类问题。
- 新行为应补充测试或说明无法自动化的验证步骤。
- 不要提交模型、视频、人脸图片、运行输出、日志、Token 或本地绝对路径。
- 修改人物匹配阈值时，同步更新 README 中的参数说明。
- 修改输出字段时，保持 JSON 字段向后兼容，或在 CHANGELOG 中明确说明。

## Pull Request 检查

提交前请确认：

- [ ] 轻量测试通过。
- [ ] Python 文件可以编译。
- [ ] README、示例和 CHANGELOG 已同步。
- [ ] 未包含模型、测试素材、运行结果或敏感信息。
- [ ] 功能符合授权使用边界。

## 报告问题

使用 GitHub Issue 模板，并尽量提供可复现步骤、命令、输入视频特征和完整错误信息。不要在公开 Issue 中上传未经授权的人脸素材。
