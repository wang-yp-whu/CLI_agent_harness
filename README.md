# CLI Agent Harness

一个可在 macOS 或 Linux 终端运行的 Python Agent Harness。可以使用本机 Ollama，在会话中调用工具、保留上下文和检查点，并显示每轮耗时及模型实报的 Token 用量。默认不接入文件、Shell、网页搜索或 MCP 工具。

## 先离线试跑

在仓库根目录执行。需要 Conda；已有 `cli-agent-harness` 环境可跳过第一条命令。

```sh
./scripts/setup-env
./scripts/run-harness --provider fake '计算 2+3'
```

预期看到 `计算结果：5`。`fake` 是确定性的离线演示后端，不需要模型或 API Key。

## 使用本地 qwen3:8b

安装 Ollama 后，先在一个终端运行 `./scripts/serve-local-model`。如果这个项目的 Ollama 已在 `127.0.0.1:11435` 运行，直接使用现有服务。在另一个终端的仓库根目录运行：

```sh
# 仅首次需要；已有本地模型可跳过
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3:8b
./scripts/run-harness --config examples/config/ollama.json --doctor
./scripts/run-harness --config examples/config/ollama.json --chat
```

聊天时输入 `/help` 查看交互命令、`/context` 查看上下文和用量、`/exit` 退出。若要测试连续工作和文件审批，先用独立的临时目录：

```sh
workspace=$(mktemp -d)
./scripts/run-harness --workspace "$workspace" --workspace-init
./scripts/run-harness --config examples/config/ollama.json --workspace "$workspace" \
  --file-tools --session demo.json --chat
```

让模型新建 `note.txt`，核对写入预览后批准；下一轮再让它读取文件。退出后用同一工作区和 `--session demo.json` 重启即可加载历史。`--resume` 则用于继续**未完成**的回合，不是恢复已结束的对话。

## 常见选择

- **云端 DeepSeek**：用 `examples/config/deepseek.json`，凭据只通过调用终端的 `DEEPSEEK_API_KEY` 环境变量传入。不把密钥保存到配置文件，也不将密钥发给模型。
- **自动 Skill**：默认关闭；`--auto-skills` 默认需要本机 Embedding。没有 Embedding 模型时，可显式用 `--auto-skills --skill-matching lexical`，也可完全不启用自动匹配。聊天模型本身不依赖 Embedding。
- **排错**：`--show-config` 查看设置及来源，`--doctor` 检查所选服务。`--show-context` 会打印上下文正文，不要将含敏感信息的输出分享或提交。

详见[模块清单](模块清单.md)，其中包含上下文、文件边界、会话恢复、MCP、权限和日志的完整用法。
