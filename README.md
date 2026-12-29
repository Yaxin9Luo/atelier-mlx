# Atelier MLX

在 Apple Silicon Mac 上运行本地千问，接入 Claude Code、Codex 或自己的客户端。看板把一次请求里的排队、输入处理、首 token 等待和后续解码分开显示。

[English quick start](docs/quickstart-en.md) · [客户端接入](docs/clients.md) · [缓存与推理策略](docs/architecture.md) · [复现实测](docs/verification.md) · [发布前检查](docs/release.md)

![模拟流量下的本机推理概览，包含速度、首 token 等待、缓存复用、峰值内存和逐请求趋势](docs/overview.png)

*示例看板使用模拟数据。真实测量单独记录在[验收说明](docs/verification.md)中。*

## 开始使用

需要 Apple Silicon、原生 arm64 终端和 [uv](https://docs.astral.sh/uv/) 或 CPython 3.12。安装脚本只写本仓库里的 `.venv` 和 Python 工具自己的缓存，不注册开机任务。已安装 Python 3.11+ 时，无需 MLX 或权重即可执行 `./atelier demo --open`，导出一份可交互的离线示例。

**第一次运行文本模型**，在仓库根目录执行下列命令。`fetch` 会下载约 2.3 GB 的公开文件。有现成权重时可以跳过下载，改用下文的 `link`。

```sh
./install.sh text
./atelier fetch qwen4
./atelier doctor
./atelier serve qwen4 --open --idle 600
```

服务只监听本机 [127.0.0.1:8765](http://127.0.0.1:8765/)。等终端显示 `Ready`，另开一个终端进入同一目录。

```sh
./atelier ask '用两句话说明前缀缓存。'
./atelier status
```

按 `Ctrl+C` 卸载模型。上面的启动命令也会在 600 秒没有推理请求后退出，打开看板不会延长驻留时间。默认不指定 `--idle` 时，进程持续运行到主动退出或触发内存保护。

**使用 27B 和多 token 预测**，先停止另一个模型，再选择这一组命令。下载包括视觉模型和配对的 MTP 草稿头，约 16.3 GB。先看 `doctor` 给出的预算。

```sh
./install.sh vision
./atelier fetch qwen27
./atelier doctor
./atelier serve qwen27 --open --idle 600
```

| 本地别名 | 固定的公开权重 | 路径 |
| --- | --- | --- |
| `qwen4` | [Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | MLX-LM 文本、全注意力 KV |
| `qwen27` | [Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) 和 [MTP-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit) | MLX-VLM 图文、混合注意力、MTP |

权重和令牌都不随仓库分发。`fetch` 固定版本，核对每个 safetensors 文件的 SHA-256，使用公开下载，不读登录令牌。推理、标定和看板不需要云端模型账户。模型别名可以自取，下面的路径需要替换为本机已有的模型目录。

```sh
./atelier link qwen4 /path/to/qwen3-4b-mlx
./atelier link qwen27 /path/to/qwen3.8-27b-mlx --draft /path/to/qwen3.8-27b-mtp
```

`link` 仅登记路径。`unlink NAME` 仅移除登记。通过 `link` 导入的文件由你管理，请选用可信的本地版本。27B 不指定草稿头也可以注册为单步解码模型。

## 哪些地方能更快

| 想检查的问题 | 命令或入口 |
| --- | --- |
| 这台 Mac 能装下多少上下文 | `./atelier doctor --json` 查看统一内存、模型体积、每位置 KV 估算和实际启动预算 |
| 多轮对话有没有省掉重复计算 | 停服后运行 `./atelier bench qwen4 --repeat 3 --open`。分别比较原请求重放、只改末尾指令与各自的冷缓存对照 |
| 哪个预填充分块或 MTP 宽度更合适 | 停服后运行 `./atelier tune qwen4` 或 `./atelier tune qwen27`。保存本机短输入配对结果，下次启动自动读取 |
| 如何检查某一条请求 | 看板点选曲线上的样本或请求表格，核对复用位置数、分块、首段可见文字、排队时间与工具往返 |
| 如何在不加载模型时复盘 | `./atelier runs` 列出记录，`./atelier report latest --open` 或 `./atelier report RUN_ID --open` 导出单文件 HTML |

每个服务只有一个模型执行线程。`--queue 3` 表示最多再排队 3 条。默认总窗口最多 32,768 个 token，默认单次输出上限最多 4,096。`--context` 包含输入和输出，不能超过按机器估算的上限。启动时可用 `--no-profile` 忽略本机标定，或用 `--prefill`、`--block 1|2|3` 覆盖参数。

## 本地数据和边界

默认目录为 `~/Library/Application Support/AtelierMLX`。也可以设置 `ATELIER_HOME`，指向自己拥有且权限为 `0700` 的专用目录。同一目录下的服务、标定和基准测试互斥。

- 服务启动时生成临时本地凭据，退出后移除。`./atelier env` 的输出包含该凭据，不要贴进聊天、日志或仓库。
- 看板只保留最近 240 条请求的性能记录，不保存提示词、回答、图片、工具参数或推理正文。`--no-record` 让指标只留在进程内。即使禁用记录，运行中的客户端仍需临时凭据文件。
- 默认仅使用 RAM。显式指定 `--ssd-mib 512` 才会把模型状态存入本地磁盘。张量有泄露输入内容的风险，文件**没有加密**。`./atelier cache` 查看占用，停服后 `./atelier cache clear --yes` 清除本应用的所有 SSD 快照。
- 本服务面向个人开发机。客户端负责工具执行、文件访问与权限判断。服务没有外网监听、云端模型回退或后台常驻安装。客户端自身的网络行为另行管理。

当前版本是本地预发布工程。已在 M4 Max 上验证 4B 端到端接入，并用真实 MLX 内核测试微型混合架构。独立版本的完整 27B 性能和长上下文压力测试仍待验收。
