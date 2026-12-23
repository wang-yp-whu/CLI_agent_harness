# 运行指南

以下命令在 macOS 或 Linux 的终端中执行。仓库已下载时，先进入仓库根目录；首次使用时用以下命令获取代码。

```bash
git clone https://github.com/wang-yp-whu/CLI_agent_harness.git
cd CLI_agent_harness
```

## 安装运行环境

安装 Conda 并确保终端可以运行 `conda --version`。首次创建环境时执行：

```bash
./scripts/setup-env
```

脚本会根据 `environment.yml` 创建名为 `cli-agent-harness` 的 Python 3.13 环境。已有该环境可直接运行下面的命令。`run-harness` 会自动使用这个环境。

可以先用离线演示后端检查启动，预期输出 `计算结果：5`。

```bash
./scripts/run-harness --provider fake '计算 2+3'
```

## 方式一：本地 Ollama 和 `qwen3:8b`

安装 Ollama，并确认终端可以运行 `ollama --version`。本地模式只需下载模型，无需 API Key。

**终端 A** 在仓库根目录启动 Ollama 并保持运行。如果项目的服务已在 `127.0.0.1:11435` 运行，可直接使用。

```bash
./scripts/serve-local-model
```

脚本在 `127.0.0.1:11435` 启动服务，使用仓库下的 `.harness/ollama/models/` 存放模型，默认设置 16,384 Token 的服务窗口。

**终端 B** 同样在仓库根目录执行。已有模型时可跳过 `pull`。

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3:8b
./scripts/run-harness --config examples/config/ollama.json --doctor
./scripts/run-harness --config examples/config/ollama.json --chat
```

`--doctor` 检查服务是否可达以及模型是否在清单中。启动聊天后，可以输入 `请调用 add 工具计算 2 + 3，并报告结果。` 验证模型生成和工具调用。

## 方式二：DeepSeek API

在 Bash 或 Zsh 中执行以下命令。输入密钥时终端会隐藏字符，环境变量供当前终端运行的 Harness 读取。

```bash
printf 'DeepSeek API Key: '
read -rs DEEPSEEK_API_KEY
printf '\n'
export DEEPSEEK_API_KEY
```

在同一个终端检查模型清单，再启动聊天。

```bash
./scripts/run-harness --config examples/config/deepseek.json --doctor
./scripts/run-harness --config examples/config/deepseek.json --chat
```

配置文件指定官方 DeepSeek 后端。可通过 `--model <模型名>` 覆盖模板里的模型名，并在诊断和聊天两条命令中使用同一模型。云端模式会将本轮上下文发送到 DeepSeek，包含已加入上下文的文件内容和工具结果。用完后可运行 `unset DEEPSEEK_API_KEY` 清除当前终端的变量。

## 交互命令和文件操作

聊天中输入 `/help` 查看命令、`/context` 查看上下文与用量、`/exit` 退出。要试用写入审批和跨轮读取，可以用临时工作区。使用 DeepSeek 时，将下例中的 `ollama.json` 换成 `deepseek.json`。

```bash
workspace=$(mktemp -d)
./scripts/run-harness --workspace "$workspace" --workspace-init
./scripts/run-harness --config examples/config/ollama.json --workspace "$workspace" \
  --file-tools --session demo.json --chat
```

输入 `请创建 note.txt，内容为 hello harness。`，核对预览后确认写入。再输入 `请读取 note.txt 并告诉我内容。`。在同一终端重跑上面的聊天命令会加载已保存的会话。回合中断时，可将命令末尾的 `--chat` 换成 `--resume`，使用相同工作区和会话继续该回合。如果 CLI 提示有调用的执行结果未知，先按提示核对外部状态，再恢复。

如果模型或端口和预期不一致，使用相同的 `--config` 并加上 `--show-config` 查看生效设置和来源。查看完整参数可运行 `./scripts/run-harness --help`。

## 连接远程 MCP 服务（以 GitHub 为例）

`--mcp-config` 同时支持本地 `stdio` 服务与远程 **Streamable HTTP** 服务，且允许在同一个 `servers` 数组中混配。远程服务要求使用 `https://`（仅本机环回地址允许 `http://`），鉴权 Token 通过 `auth_env` 或 `header_env` 从环境变量注入，不写入配置文件。

以 GitHub 官方远程 MCP Server 为例，参考模板位于 `examples/config/mcp-github.json`（默认使用只读端点 `/mcp/readonly` 并启用 `repos,issues,pull_requests` 工具集）。先在当前终端设置 GitHub Personal Access Token（PAT）：

```bash
printf 'GitHub MCP PAT: '
read -rs GITHUB_MCP_PAT
printf '\n'
export GITHUB_MCP_PAT
```

然后启动聊天并加载该 MCP 配置（使用本地 Ollama 时将 `deepseek.json` 换成 `ollama.json`）：

```bash
./scripts/run-harness --config examples/config/deepseek.json \
  --mcp-config examples/config/mcp-github.json --chat
```

进入聊天后可用 `/mcp` 查看服务状态与已加载工具数、`/mcp check github` 探测延迟、`/mcp restart github` 在断连后手动重连。如需开启写入类 GitHub 工具，可将配置中的 `url` 改为 `https://api.githubcopilot.com/mcp/` 并移除 `X-MCP-Readonly` 与 `default_tool_effect`（未声明为 `read_only` 的工具默认需要人工审批）。用完后可运行 `unset GITHUB_MCP_PAT` 清除环境变量。

## 切换上下文组装策略

默认策略为 `default`（同 `recent5`）。可通过 `--context-strategy` 指定 `full`、`budget`、`dialogue_only`、`tool_decay` 或 `cache_friendly`：

```bash
# 省 Token 模式：折叠历史工具输出，当轮仅保留最新 2 条完整输出
./scripts/run-harness --config examples/config/deepseek.json \
  --context-strategy tool_decay --chat

# 前缀缓存友好模式：固定前缀与工具顺序、动态层下沉、Append-Only + 水位线归档
./scripts/run-harness --config examples/config/deepseek.json \
  --context-strategy cache_friendly --chat
```

在聊天中可随时使用 `/context list` 查看全部内置策略、`/context mode cache_friendly` 实时切换策略，或用 `/context compact` 手动触发一次冻结归档。

## 启用长期记忆

结构化长期记忆默认以 Markdown 真源保存在工作区的 `.harness/memory/` 目录（SQLite 向量缓存可随时删库重建）：

```bash
./scripts/run-harness --config examples/config/ollama.json \
  --use-memory --memory-tools --memory-auto-extract --chat
```

- `--use-memory`：按当前输入混合检索相关长期记忆并作为参考资料注入上下文（可叠加 `--use-global-memory` 检索全局记忆）。
- `--memory-tools`：向 Agent 暴露受控的 `memory_search` 与 `memory_propose` 工具。
- `--memory-auto-extract`：每轮回复后自动抽取候选记忆写入 `pending/` 待确认池。

聊天中可使用 `/memory list`、`/memory pending`、`/memory confirm <id>`、`/memory search <关键词>`、`/memory reindex` 等子命令在线管理记忆。

