# 开源范围与发布检查

[Atelier MLX](../README.zh-CN.md) 是独立的本地推理工具。本仓库原创代码和说明按 [MIT](../LICENSE) 许可发布。第三方依赖和模型分别遵守上游许可，仓库不附带权重、客户端、用户记录或可执行安装包。

## 组件来源

| 内容 | 来源及用途 |
| --- | --- |
| 本机推理运行时 | [MLX](https://github.com/ml-explore/mlx)、[MLX-LM](https://github.com/ml-explore/mlx-lm)、[MLX-VLM](https://github.com/Blaizzy/mlx-vlm)，从 Python 环境加载 |
| 分词模板及文件下载 | [Transformers](https://github.com/huggingface/transformers)、[Hugging Face Hub](https://github.com/huggingface/huggingface_hub)，只在显式 fetch 时请求公开模型文件 |
| 权重 | 见[预设清单](../atelier_mlx/catalog.py)的仓库、版本和摘要。下载与使用须单独检查模型卡条款 |
| 本地代码 | 从早期实验服务中提取的混合前缀管理、视觉特征复用、验证器适配和思考档位，配以独立 CLI、服务、配对标定、指标和回放 |
| 可选客户端与测试 | 已安装的 Claude Code、Codex CLI 和 Playwright，在单独的集成脚本中使用。客户端可执行文件和浏览器不随包分发 |

`fetch qwen27` 默认下载主模型与 MTP 草稿头。另有兼容[本地 4 位 DFlash 2 草稿模型](../atelier_mlx/config.py)的实验路径，需自行提供权重并用 `link --draft` 登记。[工具解码对照](../benchmarks/agent27.md)使用同一个主模型目录。仓库没有集成外部推理服务、ANE、跨前缀拼接或训练任务。视觉验证器适配依赖固定版本的内部接口。外部依赖升级时需要重新验证。

## 发布前检查

1. 在全新环境安装核心包，验证标准库测试、静态资源和独立 wheel。再用有 Apple Silicon 的机器按[验收步骤](verification.md)检查运行时。
2. 检查 Git 历史、待提交文件和 wheel 内容。排除本地路径、凭据、权限配置、用户请求、报告、磁盘缓存、浏览器、模型与第三方可执行文件。示例截图只使用合成输入。发布实测时先筛选可公开的计数和耗时，再从这些字段[生成离线回放](../benchmarks/replay.py)，移除运行标识与时间戳。
3. 检查模型仓库和固定版本的可达性。当前验收复用了本地已有权重，未做全量联网下载。避免把安装包依赖下载与应用运行时的离线承诺混为一谈。
4. 如果要发布 27B 性能数字，先给出完整模型、芯片、系统版本、上下文、输出长度、采样设置、冷暖状态、试次数和输出对照。标出失败与未完成的窗口。
5. 发布新版本前，核对首页和[复现记录](verification.md)的数字，确认英文与中文说明和当前代码一致。

构建本地 wheel 的命令为 `uv build --wheel`。检查内容可用 `.venv/bin/python -m zipfile -l dist/atelier_mlx-0.1.0-py3-none-any.whl`。源码入口为 `./atelier`，安装 wheel 后的命令为 `atelier-mlx`。
