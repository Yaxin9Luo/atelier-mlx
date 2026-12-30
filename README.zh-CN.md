![Atelier MLX 在 Apple 芯片上运行千问。M4 Max 上，Qwen3.8-27B 生成工具调用时，单步解码达到 16.38 token/s，MTP 宽度 3 达到 24.47 token/s。](docs/atelier.svg)

[English](README.md) · [长任务指南](docs/agent-memory.md) · [客户端接入](docs/clients.md) · [27B 实测](benchmarks/agent27.md) · [4B 实测](docs/verification.md) · [MIT](LICENSE)

**Atelier MLX 让编程助手在 Apple 芯片的 Mac 上使用本地千问。** 你可以接入 Claude Code、Codex CLI 或自建客户端。切换项目时保留常用前缀，发送下一轮工具结果前预估窗口，等待测试时释放模型内存。看板会显示每次请求省了多少计算、时间花在了哪里。

## 36 GiB 的 Mac 能做到什么？

在一台 M4 Max 上运行 4-bit Qwen3.8-27B。三行是各自有对照的独立实验。

| 场景 | 对照 | 改动后 |
| --- | ---: | ---: |
| 生成下一次工具调用 | 单步 16.38 token/s | MTP 宽度 3 达到 **24.47 token/s** |
| 切回原项目的相同请求 | 首 token 等 13.973 秒 | 留出 320 MiB 缓存，等 **54 毫秒** |
| 在 2,304 个位置内改四个文件 | 全历史完成 3/4 阶段 | 客户端交接一次，完成 **4/4** |

多 token 预测（MTP）把解码吞吐提高了 49%。五种配置共 30 次热缓存生成，与各自的贪心参考输出逐 token 一致。但每种配置都只选对了 **4/6** 次工具动作。切回项目那次，模型仍驻留在内存，复用了 1,837 个输入位置中的 1,836 个。前缀变化后可能无法命中。小窗口实验使用自建测试客户端，每个条件只跑了一次。[查看逐项测量和失败案例](benchmarks/agent27.md)

## 回放一次真实的 Claude Code 会话

用 Python 3.11+ 在本地打开交互式 HTML。这个步骤无需模型、推理服务或 API 密钥。

```sh
git clone https://github.com/Yaxin9Luo/atelier-mlx.git
cd atelier-mlx
python3 -m benchmarks.replay_native --open
```

从「**27B 常规**」切到「**27B 提前摘要**」，点选第 **005** 次请求。这轮摘要用了 75.32 秒，达到 1,536 个输出 token 的上限。

![27B 提前压缩的离线回放。第 3、5 次请求都在生成摘要，第 5 次用完了输出预算。](docs/overview.png)

**解码更快，任务却可能做得更久。** 本机已安装的 Claude Code 在隔离目录中只使用 Read 和 Edit。两次运行都通过了四个文件的外部测试。按窗口设置阈值时总用时 **109.13 秒**。强制提前压缩的那次用了 **213.11 秒**，最终回复也没遵守只返回工单号的要求。两次摘要就占了 131.59 秒。两轮组织编辑的方式也有变化，每个条件只测了一次。[核对这 14 条请求](benchmarks/agent27.md#native-claude-code)

这份回放共 12 组、132 条请求，包含 [4B 失败后续做实验](benchmarks/serving.md#when-native-compaction-loses-the-task)。另有 60 条 27B 交接和切换项目的实测请求，用 `python3 -m benchmarks.replay27 --open` 打开，点「上下文」查看输入、复用和输出预留。系统 Python 较旧时，可用 `uv run --no-project --python 3.12 -m benchmarks.replay_native --open`。

## 在自己的 Mac 上运行

使用原生 arm64 终端和 [uv](https://docs.astral.sh/uv/) 或 CPython 3.12。在仓库根目录选择一个模型。安装脚本创建 `.venv`，执行 `fetch` 才会下载模型权重。

### 先试 Qwen3 4B

```sh
./install.sh text
./atelier fetch qwen4
./atelier serve qwen4 --open --idle 600
```

[文本模型](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)下载约 2.3 GB。已有权重时，用 `./atelier link qwen4 /path/to/model` 代替下载。等终端打印 `Ready`，在同一目录另开终端。

```sh
./atelier ask '用两句话解释前缀缓存。'
./atelier status
```

[实时看板](http://127.0.0.1:8765/) 只在本机开放。按 Ctrl+C 停服。这个示例也会在空闲十分钟后退出。

### 为 Qwen3.8-27B 预留内存

先停掉 4B 服务。[27B 模型](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)和 [MTP 草稿头](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit)合计下载约 16.3 GB。已有权重时，用 `./atelier link qwen27 /path/to/model --draft /path/to/mtp` 代替下载。

```sh
./install.sh vision
./atelier fetch qwen27
./atelier doctor
./atelier plan qwen27 --context 16384 --max-output 2048 --reserve-mib 5632
```

`plan` 在不加载权重的情况下估算冷启动余量。若可接收的输入为零，建议先腾出内存。下面的配置为其他应用留出 5.5 GiB 余量。其他程序突然申请大量内存时，推理仍可能被中断。

```sh
./atelier serve qwen27 --context 16384 --max-output 2048 --reserve-mib 5632 \
  --start-standby --cache-idle 120 --standby-after 300 --no-record --open
```

先在 CPU 上准备分词器，第一条能接收的生成请求到来时才载入权重。空闲两分钟清前缀，五分钟卸载模型，端口继续可用。内存充足时可加 `--hot-mib 320` 来保留部分闲置分支。不同项目请指定不同会话标签。

```sh
./atelier count '解释这次改动。' --max-tokens 512 --next-tokens 3000 --session project-a
```

这里仅对示例文字计数。要把工具定义和历史都计入预算，请用 `count --request` 传入完整的 Messages 请求。[接入 Claude Code](docs/clients.md#claude-code) · [接入 Codex CLI](docs/clients.md#codex-cli) · [长任务配置](docs/agent-memory.md)

## 谁负责记忆和任务恢复？

**客户端保留任务，Atelier 复用计算。** 如果一条要求在摘要里丢了，命中 KV 缓存也找不回它。

| 组件 | 职责 |
| --- | --- |
| Claude Code、Codex CLI 或自建 Agent | 发送本轮历史和工具定义，控制权限、执行工具、回传结果，决定何时生成摘要。这里使用原版客户端。 |
| [推理服务](atelier_mlx/server.py) | 预估窗口、检查内存、运行模型、校验支持的工具调用格式、流式返回。可选 `--compact-tools` 会在推理时摘录较早的工具结果，可能损失细节。 |
| [本地缓存](atelier_mlx/cache.py) | 在同一有效位置恢复注意力 KV 与 GDN 循环状态。闲置 RAM 分支和 SSD 恢复分别设置预算，按需开启。 |
| [可选交接工具](docs/agent-memory.md#离线检查点) | `handoff save`、`check` 和 `brief` 记录文件指纹、核对变化、整理已上报的测试结果。调用方负责提供任务、运行测试、把交接说明送进新会话。 |

清单中任何一个文件发生变化，`brief` 都会拒绝输出旧结论。未列入清单的文件无法核查。[实验客户端](scripts/check_long_agent.py)通过 [WindowBudget 和 Handoff](atelier_mlx/handoff.py) 预测窗口余量，在一组工具调用结束后交接。单独启动推理服务不会给 Claude Code 加上这套流程。

## 怎么选择优化策略？

- **前缀复用。** 在 Qwen3-4B-Instruct-2507 上只改末尾指令，2,198 个位置复用了 2,184 个。输出 96 个 token 的引擎总耗时中位数从 2.698 秒降至 0.885 秒。每个条件做三组配对，逐对计算加速比再取中位数，改末尾为 **3.03×**，原样重试为 **2.98×**。[测量方法](docs/verification.md) · [原始计时](benchmarks/m4-max-qwen3-4b.csv) · `python3 -m benchmarks.replay --open`
- **内存。** 27B 在 11,058 个位置时，注意力缓存从原生精度的 704 MiB 降到 4 位的 198 MiB。量化后最后一次扩展的首 token 更慢，循环状态仍需单独留出内存。建议先用原生精度和完整工具结果。[缓存实测](benchmarks/agent27.md) · [信息保留实验](benchmarks/memory.md)
- **解码。** 另行登记的 DFlash 2 草稿模型在工具提示上达到 25.03 token/s，权重存储比 MTP 多约 0.8 GiB。实验性的复制加速能帮助文件改写，在短篇新代码测试中反而变慢。[推理服务实验](benchmarks/serving.md) · [早期原型](benchmarks/mtp27.md) · [引擎版本对照](benchmarks/prefix27.md)

<details>
<summary>为什么之前 27B 跑到过 32.05 token/s？</summary>

[早期原型](benchmarks/mtp27.md)用了一条有 7,077 个输入位置的提示，MTP 宽度 3 使贪心解码中位数从 **20.24** 提至 **32.05 token/s**。本页开头的工具调用测试用了三条较短的提示。原型数据单独报告，其加速比也不能和 4B 前缀复用的结果相乘。

</details>

停服后运行 `./atelier bench qwen4 --repeat 3 --open` 做本机配对测量，或用 `./atelier tune qwen4` 标定预填充分块。已有记录时用 `./atelier report latest --open` 查看最近一次。排队、首个模型 token、解码分别计时。第一段可见文字可能更晚出现。

## 本地数据和适用范围

服务在 `127.0.0.1` 上运行，单个模型工作线程配合有界队列。Messages、Chat Completions 和无状态 Responses 支持[列出的协议子集](docs/clients.md)。27B 仍是实验性路径，四文件任务无法证明它能长时间稳定处理任意真实仓库。

请勿分享 `./atelier env` 的输出。每次运行最多保存 240 条指标，不记录提示词、回答、图片或工具参数。`--no-record` 让指标只留在内存中。**SSD 快照默认关闭，开启后以未加密形式保存。** 交接清单也可能暴露文件名。模型推理没有云端回退，第三方客户端自行管理联网与日志。[存储与安全](SECURITY.md) · [发布范围](docs/release.md)

[贡献指南](CONTRIBUTING.md) · [提交问题](https://github.com/Yaxin9Luo/atelier-mlx/issues) · [MIT 许可证](LICENSE)

底层使用 [MLX](https://github.com/ml-explore/mlx)、[MLX-LM](https://github.com/ml-explore/mlx-lm) 和 [MLX-VLM](https://github.com/Blaizzy/mlx-vlm)。仓库提供[固定版本和权重摘要](atelier_mlx/catalog.py)，模型和客户端程序单独分发，适用各自的许可。
