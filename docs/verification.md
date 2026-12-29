# 本地验收与复现

2026-12-29 · Apple M4 Max · 36 GiB 统一内存 · CPython 3.12.8。使用 [macOS 依赖约束](../constraints-macos-312.txt) 中的 MLX 0.33.0、MLX-LM 0.32.2、MLX-VLM 0.8.6 和 Transformers 5.27.1。以下为单台机器上的工程验收，未做跨机器性能排名。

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

## 混合架构

已按 [固定清单](../atelier_mlx/catalog.py) 核对本地 4B、27B、MTP 共 5 个权重文件的 SHA-256。用实际分词器检查两种模型的中途 system 消息，以及 27B 的 off、low、medium、xhigh 模板。这些步骤没有加载完整 27B 推理权重。

`scripts/check_hybrid.py` 在真实 MLX 上随机初始化微型混合语言层、视觉编码器及 MTP 草稿头，使用合成 ID 和替代的反分词器。检查单步、MTP 2、MTP 3 的 8 个贪心输出 ID 一致，换图和重排后回退匹配冷算，图像位置预估正确，8 个 KV 和循环状态张量跨磁盘读写逐字节一致。

独立版完整 27B、多种长度、多温度采样、实际图片序列和持续负载仍待单独验证。没有加载大型模型做验收，也没有使用云端模型、付费推理、训练或权重编辑。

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
