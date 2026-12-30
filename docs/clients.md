# 本机客户端

启动 `./atelier serve qwen4 --idle 600` 后，在仓库根目录的第二个终端执行。先用 `./atelier ask '请回答 OK'` 检查入口。所有示例默认 8765 端口，换端口时要一起改 `serve`、`env`、`ask` 及测试命令。

## 不碰账户配置的接入验收

如果连续只收到错误回执，可以先在看板查看“末尾工具全部报错”。`serve --max-failed-rounds 3` 可让三轮全失败后的下一次文本 Messages 生成直接返回 422。这个限制可能提前结束正常的文件探索，默认关闭。见[工具诊断](agent-memory.md#判断工具调用有没有进展)。

macOS 上可用下面两条命令。第一条使用临时回声服务，第二条会让正在运行的本地模型生成简短回答。脚本要求已安装的客户端，缺其中之一时加 `--client claude` 或 `--client codex`。

```sh
.venv/bin/python scripts/check_clients.py
.venv/bin/python scripts/check_clients.py --port 8765
```

脚本为客户端创建空的 HOME、独立的临时配置和工作目录。通过 macOS 的 `sandbox-exec` 限制套接字到本次本地端口。Claude Code 使用 bare 模式并关闭工具。Codex 使用只读模式，不加载用户配置。两者只回答一个单词，完成后删除临时目录。测试环境中没有云端模型凭据。这是协议测试，不能代替完整编程任务的验收。

### 按需加载

同时使用 `--start-standby --standby-after 300`，即可在同一个地址跨越多次卸载。`GET /health` 返回进程状态。客户端在 `GET /ready` 返回 200 且状态为 `standby` 时可提交请求，第一条有效生成需等待模型加载。给客户端留出加载、预热和预填充时间。`headroom` 表示尚无足够内存唤醒，`/ready` 返回 503，仍可计数。生成前会再次检查实时余量，内存不足返回 429。超窗返回 400，应先减少历史或输出预算再发。详见[待机策略](agent-memory.md#只在需要时占用模型内存)。

### 只检查预算

`./atelier count --request --json --session project-a < request.json` 使用同一回环服务的计数接口。输入采用 Messages 的 JSON 格式。也可以用 `./atelier count '检查代码' --max-tokens 512 --next-tokens 2048` 计一条用户消息。后者不包含原生客户端自己的系统指令和工具。命令只输出统计数据，不生成、不更新前缀。详细字段见[预检结果](agent-memory.md#如何读预检结果)。

## 普通终端

以下示例使用子 shell，退出后不会改写父 shell 的设置。先检查 `env` 命令是否成功，否则应直接退出，以免误用已配置的远端提供商。不要在开启命令跟踪的 shell 中执行。示例会启动真实客户端，客户端可能有自己的网络连接与日志设置。需要隔离时优先用上面的测试脚本。

### Claude Code

```sh
(
  set +x
  settings=$(./atelier env claude) || exit 1
  eval "$settings"
  export CLAUDE_CODE_MAX_OUTPUT_TOKENS=512
  claude --bare --no-session-persistence --strict-mcp-config --setting-sources "" \
    --disable-slash-commands --model "$ANTHROPIC_MODEL" --tools "" \
    --system-prompt 'Answer briefly.' -p 'Reply with the word apricot.'
)
```

使用本地 `ANTHROPIC_BASE_URL` 和临时 `ANTHROPIC_AUTH_TOKEN`。模式、工具权限和会话保留由客户端控制。传入的输出上限应不高于服务端 `--max-output`。[网关配置](https://code.claude.com/docs/en/llm-gateway)与[命令行参考](https://code.claude.com/docs/en/cli-reference)。

### Codex CLI

```sh
(
  set +x
  settings=$(./atelier env codex --session project-a) || exit 1
  eval "$settings"
  codex exec --ephemeral --skip-git-repo-check --no-subagents \
    --web-search disabled --sandbox read-only --ignore-user-config \
    --model "$ATELIER_MODEL" -c 'model_provider="atelier"' \
    -c "$ATELIER_CODEX_PROVIDER" \
    -c "model_context_window=$ATELIER_CONTEXT" \
    -c "model_auto_compact_token_limit=$ATELIER_COMPACT_AT" \
    -c 'model_auto_compact_token_limit_scope="total"' \
    'Reply with the word apricot. Do not use tools.'
)
```

该配置使 Codex 在本次进程使用本地 HTTP Responses。服务端的上下文上限和约 80% 可用输入阈值传入客户端，计数包括固定前缀。Codex 自行决定何时总结，仍可能被单次大型工具结果挤出窗口。`ATELIER_CODEX_PROVIDER` 只含回环地址与环境变量名。它通过 `env_http_headers` 转发项目标签。只执行 `eval` 而漏传 `-c` 参数不会启用该提供商。

客户端须随请求提供当前完整历史。接口将命名空间中的函数映射为 `space__function`，在返回调用和接收历史时还原对应关系。普通工具与映射后的名称冲突时，整次请求返回 400。[Codex 配置参考](https://developers.openai.com/codex/config-reference)与[函数分组说明](https://developers.openai.com/api/docs/guides/function-calling)。

### Python 标准库

```sh
(
  set +x
  settings=$(./atelier env openai) || exit 1
  eval "$settings"
  .venv/bin/python examples/local_chat.py
)
```

## 协议范围

`/v1/` 下的路由都需要 `Authorization: Bearer …` 或 `x-api-key`，凭据每次启动更新。`X-Atelier-Session` 是本机缓存隔离标签，缺省 `local`。给不同项目传不同的标签。标签不代替用户身份验证。

| 路由 | 已支持的子集 |
| --- | --- |
| `GET /v1/models` | 当前正在提供服务的本地别名 |
| `POST /v1/messages` | 文本、内联图像、tool_use 和 tool_result、SSE |
| `POST /v1/messages/count_tokens` | 应用模板、按图像尺寸估算真实展开数，不运行视觉编码器 |
| `POST /v1/chat/completions` | messages、内联 data URL、function、SSE、可选 usage |
| `POST /v1/responses` | instructions、input、function_call 和 function_call_output、namespace、HTTP SSE |
| `GET /health` | 服务进程仍能响应时返回 200，附当前状态与排队数 |
| `GET /ready` | 只有当前可接单才返回 200，其余状态返回 503，附当前状态与排队数 |
| `GET /api/status` | 本机看板指标，需请求头 `X-Atelier: board`，不含凭据 |

### 代码编辑与取消

Messages 的 [工具错误标记](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) 会随调用 ID 一起配对。Qwen 模板仅渲染工具正文，引擎在失败结果前添加 `[tool_result is_error=true]`，仍在工具角色内。成功结果保持原文。相同内容改为失败结果后会重新分词和校验相应前缀。

调用方决定是否执行工具，仍需校验完整参数、路径和权限。引擎解析 4B 的 JSON 和 27B 的标签格式，只接受已声明的名字。检查顶层必填字段、基本类型和明确禁止的额外字段。保留字符串里的缩进、字面量 `null` 和文件结尾换行，整数不经浮点转换。参数不完整、重复、被截断或在中途出现推理标记时，整组调用退回为可见文本。不要把文本当作可执行工具指令。复杂 JSON Schema、标签转义和任意嵌套的模板标记不在兼容承诺内。

等待生成的队列和短文本计数各有独立的槽位。断开连接后，尚未开始的请求会从队列移除，不会排到队首再运行。看板分开展示排队中撤回的次数与已经开始后中断的请求。活动推理只能在观察到断开、并且当前计算步骤返回后才能取消。取消不会撤销客户端已经执行的文件改动。

启动脚本可轮询 `/ready`。`ready` 和 `standby` 返回 200，后者收到有效生成请求时才加载模型。其余状态返回 503。`starting` 代表加载，`warming` 代表内部预热，`headroom` 表示待机时唤醒余量不足，`pressure` 表示内存压力或读数不可用，`busy` 表示队列已满，`stopping` 表示正在卸载。探测结果不预留队列位置，请求到达时仍会重新判断。启动或退出期间也可用 `/health` 判断进程是否响应。

- 单次一个回答。可传 `temperature`、`top_p`、`seed`、`stream`，并使用对应协议的输出上限。缺省采样参数为 0.5、0.91 和 8482，未指定上限时最多 1,024 个输出 token。`ask` 默认请求 256。
- 一组并行调用的结果须连续提交。服务按调用 ID 将文本和对应图片一起还原到调用顺序，再套用模型模板。并行调用的 ID 缺失一部分、重复或无法配对会返回 400。两端全部无 ID 时只支持等数、同序提交。调用 ID 本身不占用模型上下文。
- 视觉路径支持 `enable_thinking: false` 和 `reasoning_effort` 的 `low`、`medium`、`xhigh`，也可放入 `chat_template_kwargs`。只有这些明确的字段控制模板。默认关闭。4B 文本路径只接收关闭模式。思考会消耗输出预算，过滤后的回答可能为空。
- HTTP 请求需要 Content-Length。允许 identity 或 gzip，压缩前后都不超过 24 MiB。只接收 base64 编码的静态 PNG、JPEG、WebP。最多 32 张，单张最多 1,200 万像素，总计最多 4,800 万像素，仍须适配上下文预算。
- 不支持远端图片、文件 ID、服务器代执行工具、previous_response_id、持久化对话、强制工具选择或严格结构化生成。未知客户端功能没有兼容承诺。
- 400 检查模型别名、工具类型、上下文和模板参数。401 在服务重启后重新获取凭据。429 表示队列已满或系统压力升高。503 表示模型还没就绪或服务正在卸载。已经开始的 SSE 出错时查看 error 事件。看板里的 499 表示请求取消。
