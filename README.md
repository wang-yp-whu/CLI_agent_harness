# CLI Agent Harness

一个面向 macOS 和 Linux 的 Python 命令行 Agent Harness，支持通过 Ollama 运行本地模型（如 `qwen3:8b`）或接入 DeepSeek / OpenAI-compatible 云端 API。Harness 负责模块化上下文组装、模型与工具循环调度、MCP 扩展、Markdown-First 长期记忆、安全审批与中断检查点恢复，并内置 Verifier 驱动评测与 Skill 自演化子系统。

**[查看运行指南](how_to_run.md)**，包含 Conda 环境配置、本地 `qwen3:8b` / DeepSeek API 启动、上下文策略切换、长期记忆管理、远程 MCP 连接以及文件审批与会话恢复示例。

## 核心能力

- **模块化上下文组装与前缀缓存优化**：通过 `ContextPipeline` 统一编排系统提示、项目规则、工具定义、历史摘要、动态参考层与近期回合，支持 `TokenBudget` 预算校准与分级裁剪。除经典的 `default`（`recent5`）、`full`、`budget` 外，新增：
  - `dialogue_only`：历史回合仅保留用户问题与最终答复，剥离历史工具轨迹；
  - `tool_decay`：近 3 轮折叠历史工具输出，当轮仅保留最新 2 条完整工具输出；
  - `cache_friendly`：固定头部与工具排序、将动态参考层与自动匹配 Skill 下沉到当轮前，配合 Append-Only 历史与水位线冻结归档，最大化 Prefix Caching / KV Cache 命中率。
  - 支持 `--context-strategy` 启动指定，以及聊天内 `/context [list|mode <策略>|compact]` 动态切换与手动归档。
- **MCP 生态集成（本地 `stdio` + 远程 Streamable HTTP）**：支持在 `--mcp-config` 中混配多个本地 `stdio` 子进程与远程 Streamable HTTP 服务（支持 JSON 与 SSE 响应、强制 HTTPS 校验、禁止重定向转发凭据、通过 `auth_env` / `header_env` 从环境变量注入密钥），内置 GitHub 官方只读 MCP 模板（`examples/config/mcp-github.json`）。支持工具/资源/提示词发现、权限分级审批，以及聊天内 `/mcp`、`/mcp check`、`/mcp restart` 健康探测与恢复。
- **长期记忆与双轨跨会话检索**：采用 **Markdown-First 真源**（`.harness/memory/` 下的 `MEMORY.md` 及 `semantic/`、`episodic/`、`pending/`、`archive/`，支持人工直接编辑并兼容旧版 `memory.json`）+ **可丢弃 SQLite 本地向量缓存**。提供词法/语义混合检索、语义冲突消解（`ADD`/`UPDATE`/`MERGE`/`NOOP`/`INVALIDATE`）、`local_only` 防云端外发隔离、滑动分块时间线跨会话检索与 `DualTrackMemoryRetriever` 双轨融合；支持 `--memory-tools`、`--memory-auto-extract`、交互式 `/memory` 管理及高频情景记忆晋升 `SKILL.md`。
- **工具调用、权限与中断恢复**：严格校验工具参数；内置文件工具限制在工作区边界内，写入前展示 Diff 预览并请求审批，编辑前核验文件版本；`AgentLoop` 支持重复工具调用抑制与循环熔断。持久化会话与 `ToolReceipt` 检查点，中断后对副作用状态未知的调用先人工核对，再从检查点继续。
- **评测与 Skill 自演化闭环**：内置 Verifier 驱动基准评测（公开/隐藏测试隔离、Docker 与受限子进程双后端沙箱、配置冻结与断点续跑）以及非参数 Skill 自演化框架（失败聚类、防过拟合修订、回归零退化门禁与自适应课程采样），配套 80 题冻结基准定义（`benchmarks/`）。

## 代码结构

| 入口 | 职责 |
| --- | --- |
| `harness/cli.py` | 解析配置、上下文策略、记忆与 MCP 参数，驱动交互聊天、流式输出与审批提示。 |
| `harness/agent_loop.py` | 驱动模型请求、工具执行、重复调用抑制与停止判断。 |
| `harness/model_adapter.py` | 将 Ollama / DeepSeek / OpenAI-compatible 请求与响应转换为统一格式。 |
| `harness/context_pipeline.py` | 模块化上下文组装管道、`ContextPolicy` 预设（`dialogue_only`、`tool_decay`、`cache_friendly` 等）与水位线归档。 |
| `harness/context_strategies.py` | 上下文策略注册表、向后兼容策略封装与 `TokenBudget` 集成。 |
| `harness/mcp_client.py` | 本地 `stdio` 与远程 Streamable HTTP MCP 客户端、多服务生命周期管理与健康检查。 |
| `harness/memory_engine/` | Markdown-First 长期记忆真源、SQLite 向量索引、混合检索、冲突消解、自动抽取、双轨跨会话检索与技能晋升。 |
| `harness/session_persistence.py` | 读写会话记录与 `ToolReceipt` 检查点，供续聊与中断恢复使用。 |
| `harness/eval/` | Verifier 驱动评测执行器、隔离沙箱验证器与运行日志遥测聚合（入口 `./scripts/run-eval`）。 |
| `harness/evolution/` | 版本化 Skill 注册表、失败归因、修订器、回归发布门禁与自适应课程（入口 `./scripts/run-evolution`）。 |
| `benchmarks/` | 冻结双源开源代码修复基准定义（`manifest.json`、`tasks/`）与记忆专项评测脚本。 |
| `tests/` | 向后兼容、模块化上下文、长期记忆、远程 MCP、评测与 Skill 演化的自动化测试套件。 |
