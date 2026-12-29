![Atelier MLX，在 Apple 芯片的 Mac 上运行千问。M4 Max 上的 Qwen3 4B 在合成输入末尾改动时，复用前缀使整次推理耗时中位数从 2.698 秒降至 0.885 秒。](docs/atelier.svg)

[English](README.md) · [长任务](docs/agent-memory.md) · [接入](docs/clients.md) · [27B 实测](benchmarks/agent27.md) · [原理](docs/architecture.md) · [MIT](LICENSE)

**Atelier MLX 让 Claude Code、Codex CLI 和自己的客户端在 Mac 上使用本地千问。** 切换任务时保留常用前缀，调用工具前估算剩余窗口，等测试时释放模型占用的内存。本地看板显示每次请求的等待、复用和内存开销。

## 复用前缀能省多少时间？

我们给 Qwen3 4B 一张 144 行的合成表格，第二次只改最后一句里的起始行号。引擎复用了 **2,198 个输入位置中的 2,184 个**，首个 token 的等待中位数从 **1.844 秒降到 45 毫秒**。后面的解码仍用时约 0.84 秒。

| 输入 | 首 token | 总耗时 | 加速比 |
| --- | ---: | ---: | ---: |
| 重放 | 1.715 → 0.016 秒 | 2.560 → 0.856 秒 | **2.98×** |
| 改末尾 | 1.844 → 0.045 秒 | 2.698 → 0.885 秒 | **3.03×** |

Apple M4 Max，36 GiB 统一内存，Qwen3-4B-Instruct-2507 4-bit，每次输出 96 个 token，仅使用 RAM。模型已预热，比较清空前缀缓存与复用缓存两种情况。耗时各取三次中位数，加速比先逐对相除再取中位数。**六组配对的贪心输出 token ID 全部一致。**

这里省下的是重复预填充时间。新问题与旧输入重合很少、回答很长或换用另一款模型时，效果会不同。[查看 12 条计时数据](benchmarks/m4-max-qwen3-4b.csv) · [查看测试方法](docs/verification.md)

## 27B 能把编程任务做到哪一步？

在一台 **36 GiB 的 M4 Max** 上，用 4-bit Qwen3.8-27B 分别测了生成、切换任务和长任务。三行来自独立实验。

| 场景 | 对照 | 开启相应策略 |
| --- | --- | --- |
| 生成下一次工具调用 | 单步解码 16.38 token/s | MTP 宽度 3 达到 **24.47 token/s**，约 1.49× |
| 切到另一个任务再回来 | 不保留分支，首 token 等 13.973 秒 | 留出 320 MiB，复用 1,836 / 1,837 个位置，等 **54 毫秒** |
| 2,304 个位置的窗口内改四个文件 | 携带全历史，完成 3/4 阶段 | 客户端预判超窗时交接一次，完成 **4/4** |

30 次热启动解码与对应的冷启动贪心输出逐 token 相同。DFlash 2 宽度 5 达到 25.03 token/s。每种策略选对工具动作的次数相同，都是 **4/6**。54 毫秒要求原分支仍在内存中且前缀匹配。四文件任务由实验客户端每种策略各跑一次，样本量不足以估计通用成功率。[逐项复核实验](benchmarks/agent27.md) · [服务性能](benchmarks/serving.md) · [内存与精度](benchmarks/memory.md)

<details>
<summary>相同输入的重试与早期原型测量</summary>

独立版在同一份 4-bit Qwen3.8-27B 权重上做了新旧引擎对照。重试 2,203 个 token 的相同输入时，新版复用 **2,202 个位置**。首 token 中位等待从 **1.093 秒降至 59 毫秒**，生成 48 个 token 的总耗时中位数从 **2.678 秒降至 1.726 秒**。六对重试逐 token 一致。首次冷算和单次改写末尾没有明显的首 token 收益。[查看 20 次测量和测试条件](benchmarks/prefix27.md)。

拆库前的原型在 Qwen3.8-27B 上测试了多 token 预测（MTP）。输入 7,077 个位置、贪心解码时，验证块宽度从 1 改到 3，解码中位数从 **20.24 提升到 32.05 token/s**。在 5,029 个位置的贪心测试里，宽度 2 又略快于 3。[五组历史对照和验证器修正过程](benchmarks/mtp27.md)单独列出。这组历史解码数据和上面的 4B 前缀加速不能相乘。

</details>

## 先试一下

只需 Python 3.11+，就能打开 27B 的交互式离线看板。5 个条件共 60 次实测请求，覆盖交接和分支复用。这个步骤不下载模型，也不启动服务。

```sh
git clone https://github.com/Yaxin9Luo/atelier-mlx.git
cd atelier-mlx
python3 -m benchmarks.replay27 --open
```

点「上下文」查看每次交接后的复用和重算。4B 实测可用 `python3 -m benchmarks.replay --open` 打开。系统自带的 Python 版本较旧时，可以用 [uv](https://docs.astral.sh/uv/) 选择或安装合适的解释器，运行 `uv run --no-project --python 3.12 -m benchmarks.replay27 --open`。

想看原生 Claude Code 在哪里花了时间，可以运行 `python3 -m benchmarks.replay_native --open`。[四文件任务回放](docs/verification.md#native-replay)提供 12 次实验、132 条请求。切换「27B 常规」和「27B 提前摘要」，再点曲线上的请求，查看摘要耗时、Read 和 Edit 次数以及工单号是否还留在输入里。

**在自己的 Mac 上推理**，请使用 Apple 芯片的 Mac、原生 arm64 终端和 uv 或 CPython 3.12。安装脚本在仓库下创建 `.venv`。`fetch` 显式下载约 2.3 GB。已有[文本权重](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)时，将下载命令换成 `./atelier link qwen4 /path/to/model`。

```sh
./install.sh text
./atelier fetch qwen4
./atelier doctor
./atelier serve qwen4 --open --idle 600
```

等终端打印 `Ready`，另开一个终端，在仓库根目录执行以下命令。

```sh
./atelier ask '用两句话解释前缀缓存。'
./atelier status
```

[实时看板](http://127.0.0.1:8765/) 只在本机开放。按 Ctrl+C 卸载模型。加上 `--idle 600` 后，连续十分钟没有推理请求也会退出，浏览看板不会延长驻留。要测自己的 Mac，停服后运行 `./atelier bench qwen4 --repeat 3 --open`。

### 长期开着端口，闲时释放内存

停掉上一条服务，再用下面的配置启动。先在 CPU 上准备分词器，收到能放进窗口的生成请求才加载权重。空闲两分钟释放缓存，五分钟卸载权重，端口保持可用。

```sh
./atelier serve qwen4 --start-standby --cache-idle 120 --standby-after 300 --no-record --open
```

另开终端，先为回答预留 512 个位置，再试算下一轮增加 3,000 个位置能否放下。预检不会触发生成。实际任务请用 `--request` 传入完整 Messages 请求，算上已有历史和工具定义。

```sh
./atelier count '解释这次改动。' --max-tokens 512 --next-tokens 3000 --session project-a
```

**窗口快满了**，先由客户端记录目标、改动路径和最后一次验证结果，压缩后重读必要的原文。服务端只能复用完全匹配的前缀。**机器可用内存不足**，待机状态仍可计数，但唤醒时可能拒绝生成。缩小窗口不会释放权重本身。[长任务配置与交接](docs/agent-memory.md) · [客户端配置](docs/clients.md)

## 怎么看一次请求

![真实 4B 离线回放，首 token 等待曲线在空缓存对照与高命中请求之间交替。第 007 条请求复用了 99.4% 的输入。](docs/overview.png)

在图中的 **4B 回放**点「首字」，再选中 **#007**。这条请求复用了 99.4% 的输入。顶部的 49.8% 是整批统计，包含六条空缓存对照。有排队记录时，实线从入队算起，包含唤醒时间，虚线只看引擎处理时间。两者都算到模型产生第一个 token，可见文字可能更晚出现。在「上下文」页查看重算、输出预留、缓存占用和分支回收。

## 方案

- **接入客户端**。Messages、Chat Completions 和无状态 Responses 共用有界队列，单个模型执行线程独占设备推理。客户端每轮发送完整历史，自行负责工具执行和权限。[接入示例和协议边界](docs/clients.md)列出了流式响应和函数调用的支持范围。
- **找出可恢复的前缀**。文本模型把 KV 缓存回退到公共前缀，至少重算最后一个位置。混合模型将注意力游标和 GDN 循环状态一同恢复。换图时，即使占位 token 没变，也会在第一张变化的图片之前截断复用。[回退流程与内存预算](docs/architecture.md)
- **跨进程恢复**。默认只用 RAM。显式启用 SSD 快照后，同一会话可以在重启时恢复匹配的前缀。4B 独立测试中，第二个进程复用了 805 / 806 个位置，第三个进程换了会话标签，命中为零。
- **在本机标定参数**。停服后执行 `./atelier tune qwen4`，比较表格与代码两种合成输入。只有输出 ID 一致、两类输入都不变慢、加速比几何均值至少达到 1.05× 时才换参数。这台 Mac 最终保留 512 的预填充分块。
- **离线复盘**。用 `./atelier runs` 列出记录，用 `./atelier report latest --open` 打开最新的一次。`./atelier demo --open` 提供另一份纯模拟的 27B 界面示例，与上面的 4B 实测分开。

## 验证范围

| 路径 | 已验证的内容 |
| --- | --- |
| `qwen4` · MLX-LM | 4-bit 文本生成、流式接口、函数调用、取消、跨进程恢复和[闲时卸载再唤醒](benchmarks/memory.md)。Claude Code 和 Codex CLI 都已通过本地协议检查。 |
| `qwen27` · MLX-VLM · 实验性 | [Qwen3.8-27B](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) 可搭配 [MTP 草稿头](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit)。首次读图时加载视觉编码器。同一份资料要多次改写末尾提问时，可考虑[可选的分叉缓存](docs/architecture.md)。 |

<details>
<summary>试用 27B 路径</summary>

先停掉其他模型。下面的下载约 16.3 GB。请先看 `doctor` 给出的运行预算，再决定是否启动。

```sh
./install.sh vision
./atelier fetch qwen27
./atelier doctor
./atelier plan qwen27 --kv-mib 1024 --hot-mib 320
./atelier serve qwen27 --context 16384 --max-output 2048 --cache-edits \
    --start-standby --cache-idle 120 --standby-after 300 --no-record --open
```

已有权重时，用 `./atelier link qwen27 /path/to/model --draft /path/to/mtp` 代替下载。不指定 `--draft` 时使用单步解码。`plan` 只做容量试算，不改变下面的启动配置。`unlink` 只移除登记，不删除模型文件。

原生 Claude Code 在单独的 [27B 四文件测试](benchmarks/agent27.md)中完成了读写。长窗口客户端回放用固定回复来隔离压缩行为。建议先用原始 KV 精度和完整工具结果，有损摘录与低位 KV 都可能改变答案。

</details>

## 本地数据

服务只监听 `127.0.0.1`，启动时生成临时凭据。请勿分享 `./atelier env` 的输出。性能记录每次运行最多保留 240 条请求，不记录提示词、回答、图片或工具参数。`--no-record` 让指标仅保留在内存里。

**SSD 快照默认关闭，开启后以未加密形式存储敏感激活。** 请将数据目录保存在私人空间。推理服务没有云端回退，第三方客户端的网络与日志行为另行管理。[存储与安全](SECURITY.md) · [发布范围](docs/release.md)

## 参与项目

[贡献指南](CONTRIBUTING.md) · [提交问题](https://github.com/Yaxin9Luo/atelier-mlx/issues) · [MIT 许可证](LICENSE)

底层使用 [MLX](https://github.com/ml-explore/mlx)、[MLX-LM](https://github.com/ml-explore/mlx-lm) 和 [MLX-VLM](https://github.com/Blaizzy/mlx-vlm)。本仓库只提供[固定版本和文件摘要](atelier_mlx/catalog.py)，不分发权重、客户端程序或凭据。依赖与权重各自适用原有许可。
