# 本地验收与复现

2026-12-29 至 12-30 · Apple M4 Max · 36 GiB 统一内存 · macOS 27.3 · CPython 3.12.8。使用 [macOS 依赖约束](../constraints-macos-312.txt) 中的 MLX 0.33.0、MLX-LM 0.32.2、MLX-VLM 0.8.6 和 Transformers 5.27.1。以下为单台机器上的工程验收，未做跨机器性能排名。

## 不加载模型复算结果

在仓库根目录运行 `python3 -m benchmarks.replay --open`。Python 3.11+ 即可。脚本从 [12 条计时记录](../benchmarks/m4-max-qwen3-4b.csv) 和[机器与标定配置](../benchmarks/config.json) 重建交互看板，复用正式基准的统计代码。去掉 `--open` 只打印结果。公开样本只提供逐对比对的布尔结果，独立核对 token ID 需要实际重跑。

## 4B 前缀复用

```sh
./atelier bench qwen4 --repeat 3 --open
```

使用 Qwen3-4B-Instruct-2507 4-bit。预热模型一次，然后做三轮，每轮四个窗口。输入为 144 行合成表格和一条要求，输入 2,198 个位置，贪心解码，输出 96 个 token。关闭 SSD。每轮先冷算 A，再重放 A，接着只改末尾得到 B，最后清空缓存冷算 B。相邻轮交换两个题目的先后顺序。各对只比较完全相同的题目。

| 配对场景 | 复用位置 / 输入 | 完全相同的输出 ID 序列 | 首 token 中位数，冷算 → 复用 | 整次中位数，冷算 → 复用 | 配对整次速度比中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原请求重放 | 2,197 / 2,198 | 3 / 3 | 1.715 → 0.016 s | 2.560 → 0.856 s | 2.98× |
| 只改末尾 | 2,184 / 2,198 | 3 / 3 | 1.844 → 0.045 s | 2.698 → 0.885 s | 3.03× |

原请求重放始终保留最后一个输入位置重新计算。每对先算各自的速度比，再对比值取中位数。任一对输出 ID 不同、输出少于 16 个 token、对照没有清空、候选没有命中时，该场景隐藏加速比。模型加载、预热和网络不在计时内。共两种高度相似的输入，重复测量不能视为六个独立任务。

收益主要来自节省重复预填充。四组的后续解码平均时间分别约 0.842、0.838、0.850、0.842 秒。不能把这个结果外推成解码吞吐增加三倍、普遍 Agent 任务加速三倍或 27B 的成绩。

## 4B 服务与磁盘

- 真实终端客户端为 Claude Code 2.1.358 和 Codex CLI 0.180.0，各通过一次隔离的单词回复测试。请求经过 Messages 和 Responses，后者带有分组工具声明。没有验证完整项目编程任务。工具往返在单独的协议测试中完成。
- 一轮服务测试共 14 个成功生成请求，覆盖三种协议、普通与流式、压缩输入、作用域隔离、两个同时到达的客户端、模型生成的函数调用和模拟工具结果回传。输入统计、三条非法请求及看板轮询不计入生成数。11 个回答只有 4 个 token，不能作为稳态吞吐基准。
- 三次独立的文本引擎进程。第一次保存 113.21 MiB，第二次从磁盘恢复 805 / 806 个位置。第三次更换会话作用域，复用位置为零。三次输出 ID 完全一致，临时快照随测试清理。
- 短输入调参用表格和代码两种负载。6 个预热窗口加 12 个计时窗口。相对 512 分块，128 和 1,024 分块的整次速度比分别为 0.9815 和 1.0031，均未达到门槛。本机继续使用 512。
- 查看实时页与回放，验证暂停刷新、恢复、选中请求、切换四项曲线、筛选、调参记录与深浅模式。桌面和窄屏回放不依赖网络。`demo` 的 27B 数据全为模拟值。

## CPU 计数与按需加载

`python -m scripts.check_active_reserve qwen4 --retry` 通过临时本地 HTTP 服务验证生成中断。真实预填充开始之后，测试只把工作线程看到的余量下调至预留值以下，不分配额外内存。检查请求被中断、权重释放、CPU 仍能计数、新请求从空缓存正常完成。单次加载的混合模型检查用 `python -m scripts.check_active_reserve qwen27 --reserve-mib 5632`。`--retry` 会额外加载一次权重。`scripts.check_hybrid` 使用微型随机模型检查层间取消和普通路径的缓存逐字节一致性。

```sh
.venv/bin/python -m scripts.check_standby qwen4 --preflight-only
.venv/bin/python -m scripts.check_standby qwen27 --preflight-only
.venv/bin/python -m scripts.check_standby qwen4 --start-standby
.venv/bin/python -m scripts.check_standby qwen4 --start-standby --ssd
```

在后两条命令末尾加 `--reload-tokenizer` 可对照每次重新加载分词器的开销。[本机对照](../benchmarks/memory.md#reusing-cpu-objects-on-wake)只覆盖 4B。排队计时包含权重加载，不能把这两段相加。

用 `.venv/bin/python -m scripts.check_reserve qwen4` 或 `.venv/bin/python -m scripts.check_reserve qwen27` 验证内存不足时保留前缀。测试加载真实模型，只对准入检查调低可用内存读数。每个模型都额外预留 1,024 MiB。可用量比下限少 1 MiB 时，服务返回 429，没有加载。恢复后给主项目生成，再次限制余量，拒绝另一项目。主项目重试时，已有的完整 KV 页可以抵扣。[实测记录](../benchmarks/agent/admission.csv)包含以下计数。

| 模型 | 冷唤醒下限 | 新项目需要 | 原项目需要 | 实际复用位置 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 4,495 MiB | 1,312 MiB | 1,096 MiB | 1,561 / 1,562 |
| Qwen3.8-27B | 18,886 MiB | 1,299 MiB | 1,203 MiB | 1,733 / 1,734 |

各模型只加载一次，两次正常生成均答对，整机没有新增换出。27B 短暂出现系统内存告警。此处只验证准入和重试，不比较性能。复验 27B 时额外监视了系统余量与换出量，未触发中止。

前两条使用本地分词器和图片预处理规则，禁止加载权重。覆盖独立 CPU 计数、卸载后的计数、HTTP 预检、生成时的预算检查及超窗拒绝。后两条实际加载模型，在同一个临时端口连续唤醒，校验答案、摘录、输入计数和卸载后 MLX 活跃内存。测试数据为合成工具历史，临时目录自动清理。默认不写 SSD。加 `--ssd` 才会为该测试写入临时激活快照。

给上面的 `check_reserve` 加上 `--parked`，在 1,024 MiB 闲置池里交替两个项目。[两组实测](../benchmarks/agent/parked_admission.csv)各答对六次，包含两次从闲置池切回以及一次带有其他闲置分支的原地重试。三次都按表中“原项目需要”放行。首次进入第二个项目时复用为零。比抵扣后的下限再少 1 MiB 时会拒绝返回。在下限处换到从未出现的项目也会拒绝。仅下调了准入检查的可用量，真实系统并未被填到只剩这些内存。27B 分组载入权重并加了实验用内存保护，系统曾短暂告警。

## 原生客户端压缩与交接

```sh
.venv/bin/python -m scripts.check_native_project qwen4 --reserve-mib 5632 \
  --context 6144 --max-output 1536 --client-percent 4
.venv/bin/python -m scripts.check_native_project qwen4 --reserve-mib 5632 \
  --context 12288 --max-output 1536 --on-failure brief
```

客户端在隔离目录中只能执行 Read 和 Edit。第一条命令比较触发摘要的时机，百分比基于客户端的十万位置参考值。服务端上限不变。第二条允许在公开测试失败后用同一目录启动一次新的客户端。`retry` 重复原请求，`handoff` 给出失败目标和检查记录，`examples` 另附公开断言，`brief` 使用本地交接命令相同的文本格式，`minimal` 在此基础上要求最小范围替换。默认 `stop` 不追加请求。交接内容确定后才检查隐藏用例，第二次也会核对前面通过的文件是否保持原样。

退出码不为零时先看末尾计数。客户端正常返回工单号、文件测试未全过也会返回失败。`initial` 与 `tests` 分别记录首次和最终的文件验收结果。`outcomes` 中的 `unchanged` 指没有改动，`structure` 表示不符合只改比较运算符的限制，`comparison` 表示通过了语法结构检查，功能测试仍有失败。[4B 结果及计数](../benchmarks/serving.md#when-native-compaction-loses-the-task)

<a id="native-replay"></a>

**离线复盘四文件任务**　从仓库根目录运行 `python3 -m benchmarks.replay_native --open`。无需下载权重。前两组是 27B 的 14 条请求，后十组是 4B 的 118 条请求。曲线「耗时」统计单次引擎时间，顶部总用时包含客户端。4B 解码时长由引擎时长减去首字时间得到，缓存大小缺失时显示横线。

竖线标出客户端生成摘要或重新开会话的位置。摘要标记依赖这版客户端在工具返回后发送的摘要指令措辞。工单号标记只核对输入或输出是否包含给定文本，首轮读取任务单前未出现属于正常现象。这些标记仅用于固定测试。读写次数是模型发出的工具调用数，最终文件是否正确由独立测试决定。各组实测时的后台负载不同，单次时差只作诊断。

## 在隔离的仓库副本里验证修复

`python3 -m scripts.check_native_repair --check-only` 使用标准库，先验证三项原版测试会分别发现预设错误，再验证可信原件能通过。`parent` 复现旧版磁盘父段错误。`budget` 与 `fork` 是人工引入的内存预算和前缀边界错误。

```sh
.venv/bin/python -m scripts.check_native_repair qwen4 --cases parent --standby
.venv/bin/python -m scripts.check_native_repair qwen4 --cases budget --standby --dependencies \
  --failure-report --trace-counts --reserve-mib 5632 --max-identical-rounds 3 --max-failed-rounds 3
```

第二条命令把可信测试在已知故障版本上的失败行、断言、实际值和期望值放进用户消息。这个选项改变了任务输入。它不会注入待改代码的位置或参考补丁。测试文件的读取回执与用户消息分别计数。

这两条命令都会加载本地权重，需要 macOS 已安装 Claude Code。每题使用独立临时目录、回环端口与空白配置，只允许 Read 和 Edit。给出故障描述、测试名和文件路径。每题最多 18 次模型请求。`reads` 和 `edits` 统计发出的动作，`read_source`、`read_test` 和 `edited_source` 需要后续请求携带对应的非错误工具回执。脚本单独核对测试文件和目录完整性，拒绝符号链接，解析源码后比较整份抽象语法树。不会运行模型写入的程序。`reference` 可能低估语义相同但写法不同的修复。`complete` 还要求上述三个回执、请求和客户端正常退出、最后一轮没有被输出上限截断。这个小实验无法估计开放仓库任务的解决率。

在 Messages 接口下，看板的「本次输入中的工具回执」包含这次请求发送的全部历史。失败数只采用客户端的 `is_error=true` 字段。重发历史会再次看到同一回执，不能将这些行相加当作不同的失败。诊断脚本中的 `failure_kinds` 是去重后的错误类别，按临时样例的回执文本归类。它不保存参数、路径、错误原文或模型写入的文件。无报错回执也不能证明补丁正确。

在小型修复实验中，`--trace-counts` 还会记录文件类别和每轮动作数。`fault_returned` 与 `assertion_returned` 核对第一次尝试编辑前，客户端在对应源码或测试文件的读取回执里是否送回了那一行。没有发起编辑时检查全部已送回的读取结果。这两个字段在服务端摘录之前计算。它们不能说明模型理解了内容。遇到没有行级记录的旧结果，回放中留空。

三个可独立切换的对照只用于这个临时实验。`--dependencies` 把项目的 Python 包和测试辅助文件放进临时目录，并核对其内容没有被改动。`--test-line` 在实验请求中标出失败断言的行号。`--full-read` 在实验请求中明确要求两份小文件都读完。后两项会改变实验输入，均不会改变线上服务接收到的用户消息。[结果与限制](../benchmarks/serving.md#what-was-in-the-read-results)

## 混合架构

运行 `.venv/bin/python -m scripts.check_load qwen27` 可以验证加载过程中止。服务按每 8 个解码层检查停机和内存信号，看板在加载期间显示解码层进度。实际 64 层的模型在首批 8 层后收到测试发出的停机信号。MLX 活跃分配增加了 1,633.56 MiB，退出加载并清理后相对起点增加 0 MiB，整机换出增量为 0。没有生成内容。这项检测验证可中断性，加载时间和输出速度需独立测量。整套加载还包括嵌入、输出层、可选草稿和预热，解码层进度不是用时百分比。

已按 [固定清单](../atelier_mlx/catalog.py) 核对本地 4B、27B、MTP 共 5 个权重文件的 SHA-256。用实际分词器检查两种模型的中途 system 消息，以及 27B 的 off、low、medium、xhigh 模板。这些步骤没有加载完整 27B 推理权重。

`scripts/check_hybrid.py` 在真实 MLX 上随机初始化微型混合语言层、视觉编码器及 MTP 草稿头，使用合成 ID 和替代的反分词器。检查单步、MTP 2、MTP 3 的 8 个贪心输出 ID 一致，换图和重排后回退匹配冷算，图像位置预估正确，8 个 KV 和循环状态张量跨磁盘读写逐字节一致。

### 独立版 27B 复验

使用现有 4-bit 27B 及 MTP 草稿头做本机离线推理。没有改动权重，也没有使用付费模型服务。下列各组条件不同，速度比不能相乘。

- **服务**。旧路径在一次冷启动中于 5.41 秒显示就绪，第 23.51 秒的请求返回 429，观察至 58 秒仍未恢复。新路径在一次独立进程中于 6.27 秒首次返回 `/ready` 200，随后两次 `ask` 都成功，退出后临时会话文件已清理。这个对照用于排查就绪条件，不能估计一般启动成功率。
- **前缀**。[20 次引擎对照](../benchmarks/prefix27.md)使用两种表格提示，六对重试输出一致。另一次把表格第 119 和 128 行的行号反复替换。第三个版本与上一版共享 1,800 个位置，旧路径无命中，新路径复用了 1,536 个位置，首 token 由 14.55 秒降到 5.10 秒。一次追加对话复用了 2,234 / 2,255 个位置，输出与清空缓存重算一致。这两项各为一个实例。
- **图片**。在清空会话并同步 MLX 后，纯文本路径的活动内存约 14,669 MiB。仅统计图片 token 后基本不变。首张 64 × 64 合成色块编码后约 15,548 MiB。第一次准备约 1.12 秒，两次清空特征重算约 0.04 秒。首张包含初次执行开销，不能把差距全部归因于加载权重。换色后重新编码，生成结果与冷算一致。测试只检查缓存和执行，未评估视觉理解质量。
- **调参**。隔离目录内 `tune` 完成 6 个工作负载预热和 12 个测量窗口，所有输出 ID 匹配。两轮短样本选择宽度 2，历史另一次测量选择宽度 3。保留默认策略和既有用户配置。未验证长时间满载、复杂图片序列和跨机器结果。
- **计时保护**。之后单独以 `bench qwen27 --repeat 2 --no-profile` 检查新版命令。四对 96-token 输出全部一致，内存压力峰值为警告，结束时已恢复正常，整机新增换出 1,060 MiB。命令行和报告均保留结果、隐藏速度比。该次运行不计入前面的 20 次新旧版对照。

### 复验草稿分块和循环状态回退

`--tiled-verify` 是混合模型的可选实验。它只在符合条件的单行文本草稿验证时启用。Metal 读取相同的 4 位权重，分组处理多个候选位置。对需要回退的 GDN 层，它保留轮初状态和本轮计算输入，只在部分采纳时重算需要留下的状态。整段拒绝时，按事务恢复原状态。普通注意力的 KV、卷积历史和上下文摘录仍走原逻辑。

先用 `.venv/bin/python -m scripts.check_tiled` 检查小张量，再用 `.venv/bin/python -m scripts.check_tiled qwen27 --bits 16` 按组读入 64 层真实权重。换成 `8` 或 `4` 可分别检验量化 KV。每组只在相同精度下比较，覆盖分支拒绝、取消、部分和全部采纳。`--time-first-group` 和 `--time-first-group --reverse` 单独测前四层的开销。宽度 3 的速度没有稳定优势。[实测表](../benchmarks/serving.md#separating-transient-verification-state-from-history)同时给出了速度和分配峰值。

看板的请求详情会显示分块投影次数、GDN 部分回退次数与总验证层次。一次草稿跨过 48 个循环层时，会计入 48 次。这里统计的是验证过程中的临时状态，与保留多少轮会话、下一轮能复用多少输入分开计算。去掉 `--tiled-verify` 即可恢复正常验证。

大量复写已有源码的场景可以在 27B MTP、原生精度 KV 上试 `./atelier serve qwen27 --tiled-verify --lookup 5`。在[完整模型配对测试](../benchmarks/serving.md#full-27b-decode-after-tiling)中，改一行再返回整份源码有收益。短 Edit 调用收益很小，新写函数的样例反而变慢。默认仍使用普通 MTP。复现脚本可附加 `--reserve-mib 5632`，保留内存不足时会中止。

## 如何重跑

在仓库根目录运行。默认单元测试只依赖标准库。可在无 MLX 环境运行；联网下载依赖和权重需另行安排。

```sh
./install.sh core
.venv/bin/python -m unittest discover -v
```

已安装 `uv` 且本机依赖缓存包含锁定版本时，可设 `UV_OFFLINE=1` 测试离线安装。另一个干净目录里验证过纯核心包、文本包、视觉包和独立 wheel。源码目录与 wheel 不共享运行环境，导出的示例 HTML 内容逐字节相同。

可选检查依赖 `./install.sh dev`。看板测试需要已有的 Playwright Chromium，也可设置 `ATELIER_BROWSER` 指向本机 Chromium 可执行文件。客户端协议检查只使用回声服务。

```sh
.venv/bin/ruff check
.venv/bin/ruff format --check
.venv/bin/python scripts/check_board.py
.venv/bin/python scripts/check_clients.py
```

以下需要 Apple Silicon 和正常内存压力。已安装 `vision` 并注册 `qwen4` 后，依次运行。前两条会主动加载微型或 4B 模型，勿在已启动的服务旁边运行。测试不自动下载权重。

```sh
.venv/bin/python scripts/check_hybrid.py
.venv/bin/python scripts/check_restart.py qwen4
./atelier tune qwen4
./atelier bench qwen4 --repeat 3
./atelier serve qwen4 --idle 600
```

服务就绪后，在第二个终端运行。客户端实测与协议探针采用合成提示。低性能设备的客户端测试可能触发超时。

```sh
.venv/bin/python scripts/check_clients.py --port 8765
.venv/bin/python scripts/probe_client.py --port 8765
./atelier report latest --open
```

`bench`、`tune` 和 `serve` 是用户主动运行的三个不同入口。基准不会修改选参，选择新配置只由 `tune` 触发。想比较单步与 MTP 的输出一致性，不能只看不同 `bench` 报告里的耗时，需要使用相同输入并比较跨模式的输出序列。

新版在计时窗口前后对比整机换出量，每秒额外采样一次内存压力。若检测到压力异常、换出量增加或关键读数缺失，已完成的 `bench` 仅保留数值和一致性结果，隐藏所有加速比，`tune` 不覆盖原配置。请求间压力仍异常时会直接中止。采样可能漏掉不足一秒的短暂波动，整机计数也包含其他进程。这些保护不会追溯修改历史报告。
