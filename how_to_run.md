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
