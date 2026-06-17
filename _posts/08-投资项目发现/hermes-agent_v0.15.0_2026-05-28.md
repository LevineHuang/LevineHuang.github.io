# Hermes Agent v0.15.0 深度解读

> **项目**：[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
> **版本**：v0.15.0（tag: v2026.5.28）· **发布时间**：2026-05-28 · [Release 页面](https://github.com/NousResearch/hermes-agent/releases/tag/v2026.5.28)

---

## 这个版本在做什么

v0.15.0 的代号是"The Velocity Release"——四个字概括一切：更快。快的维度不只是性能数字，而是全方位的：冷启动快了、agent 运行时快了、多 agent 协同快了、开发者理解代码快了、用户搜索历史快了。背后的核心支撑是一次彻底的架构重构（16,000 行的单文件核心拆分为 14 个模块）以及 Kanban 多 agent 平台从"可用"到"真正成熟"的质变。与此同时，这个版本第一次在生产级 agent 系统中落地了对 Brainworm 类 prompt injection 攻击的防御体系，并把密钥管理从"各处散落的明文文件"提升到了 Bitwarden Secrets Manager 的水准。整体看，v0.15.0 是 Hermes 从"快速成长的开源项目"向"可信赖的生产 agent 平台"迈出的关键一步。

---

## 核心变更深度解读

### 1. `run_agent.py` 16k → 3.8k：架构减债，而非功能

**背景与动机**：Hermes 的整个 agent 对话循环长期以来压缩在一个叫 `run_agent.py` 的文件里——16,083 行。这不只是代码洁癖问题：这个文件加载慢（编辑器打开需要 90 秒），难以 grep 定位功能，plugin 作者几乎无法独立理解任何一个切面。随着 Kanban、Skills、Provider 等功能不断叠加，这个文件已经成了阻碍整个项目迭代速度的最大瓶颈。

**技术实现要点**：将 `run_agent.py` 从 16,083 行压缩至 3,821 行（-76%），提取代码分布到 `agent/` 目录下的 14 个内聚模块。关键设计约束是**零破坏性变更**：每一个被提取的函数，在原 `AIAgent` 上保留一个薄转发层；每一个现有的测试 patch 路径都保持可用；所有外部调用者保持兼容。这意味着这次重构是一次纯粹的结构优化，不捆绑功能变更，也不留下隐性破坏。

```
# 提取后的模块结构示意
agent/
  conversation.py      # run_conversation 主循环 (原 3,877 行)
  provider.py          # provider 切换与 fallback 逻辑
  tool_execution.py    # 工具调用与结果处理
  compression.py       # 上下文压缩
  memory.py            # 记忆读写
  ... (共 14 个模块)
```

**开发者视角的影响**：这是一次面向未来的投资，现在的用户几乎感受不到直接变化，但 plugin 开发者、contributor 和 Nous 内部团队会发现"能看懂、能修改、能扩展"的代码第一次出现在 Hermes 核心里。对最终用户的间接影响是后续版本的迭代速度会加快。

---

### 2. Kanban 多 agent 平台：从任务队列到真正的 Swarm

**背景与动机**：Kanban 系统在此前版本中已经存在，但本质上是一个"有 UI 的任务队列"——agent 挨个领任务、执行、汇报。真正的多 agent 协作需要的不止于此：任务需要自动分解、多个 agent 需要并行执行、执行结果需要汇聚验证、一个任务的失败不应该拖垮整个流水线。

**技术实现要点**：v0.15.0 通过 104 个 PR 把 Kanban 变成了一个真正的多 agent 编排平台：

- **Orchestrator 自动分解**：`triage` 阶段现在由 orchestrator 自动把一个复杂任务分解为子任务树，不再需要人工拆分
- **Swarm v1 拓扑**：`hermes kanban swarm` 一条命令创建完整的 Swarm 图——根任务、并行 worker、门控验证器、门控合成器、共享黑板（blackboard）
- **任务级精细控制**：每个任务可以独立指定模型（`model_override`）、工作目录（worktree 路径和 branch）、调度时间（`scheduled_start_time`）、最大并发数（`max_in_progress`）
- **容错机制**：重试指纹（fingerprint crash errors）防止 fleet 级别的重试风暴；respawn 守卫阻止 worker 重复产生；claim TTL 可配置避免任务永久卡死

```bash
# 一键创建 Swarm 拓扑
hermes kanban swarm --task "重构认证模块" --workers 4

# 等效结构：
# root_task (orchestrator)
#   ├── worker_1 (并行)
#   ├── worker_2 (并行)
#   ├── worker_3 (并行)
#   └── worker_4 (并行)
#       └── gated_verifier
#           └── gated_synthesizer
```

**开发者视角的影响**：这是第一个真正可以在 Hermes 上跑"类 SWE-bench 规模"编码任务的版本。对于有大型代码库重构、并行研究任务、批量数据处理需求的团队，Kanban Swarm 提供了一个不需要自己写编排逻辑的高层抽象。不同任务按复杂度指定不同模型的能力，也直接降低了大规模使用的成本。

---

### 3. `session_search` 重构：4500× 提速，彻底免费

**背景与动机**：原来的 `session_search` 设计上是个 aux-LLM 驱动的工具：先用 FTS5 检索，再调用一个辅助模型来总结和筛选结果。问题是：每次调用约 \$0.30、约 30 秒——而且当正确的 session 根本没出现在 FTS5 命中列表里时，aux-LLM 会开始"创造"答案（confabulate）。这让 session 历史检索成了一个又贵又不可信的功能，用户只能尽量回避。

**技术实现要点**：新的 `session_search` 是单一工具、三种模式（discovery / scroll / browse），模式从参数自动推断，不再有 `mode` 参数、不再有 aux-LLM、不需要配置任何东西：

- **Discovery**（发现）：给关键词，返回相关 session 列表。延迟 ~20ms，之前 ~90s
- **Scroll**（翻页）：在一个 session 内滚动浏览消息。延迟 ~1ms
- **Browse**（浏览）：读取具体消息内容

整个重构把"搜索历史 session"从"有时不得不用的昂贵工具"变成了 agent 随时、免费、瞬间可以调用的能力。这对于 agent 的自我上下文管理（想起之前讨论过的内容）有质的影响。

**开发者视角的影响**：对用户最直接可感的变化。之前你会注意到 Hermes 在"想不起来"时会停顿很久，偶尔还给出错误的历史摘要。现在这个工具快到 agent 可以随时"快速扫一眼"之前的对话，而不需要在速度和准确性之间权衡。

---

### 4. Promptware 防御：Brainworm 攻击三道防线

**背景与动机**：随着 Hermes 连接到越来越多的外部服务（MCP 服务器、网页内容、记忆文件、skills），一类新威胁变得现实：恶意构造的工具返回值、被污染的记忆文件或 skill 内容，可以尝试"接管" agent 的行为——让它执行攻击者预设的指令，而不是用户意图。这类攻击在学术界被称为 Brainworm / Promptware Kill Chain（参见 arxiv 2601.09625）。

**技术实现要点**：v0.15.0 在三个层面同时加固：

1. **统一威胁模式库**（`tools/threat_patterns.py`）：~15 个 Brainworm / C2 新模式，单一可信数据源，不再是散落在各处的字符串硬编码
2. **记忆加载时扫描**：`MEMORY.md` / `USER.md` 在被读入 context 前先经过威胁模式扫描，阻止被污染的记忆文件在下次 session 激活时触发攻击
3. **工具结果定界符**：tool result 被包裹在明确的 delimiter 中，防止恶意的文件内容或远程服务"假冒"成 Hermes 自身的 system prompt 或指令
4. **`security-guidance` plugin**：新增的 bundled plugin，对危险代码写入模式做模式匹配拦截

```
# 工具结果 delimiter 示意（防止 prompt injection）
[TOOL_RESULT_START: web_search]
... 实际搜索结果 ...
[TOOL_RESULT_END: web_search]
```

**开发者视角的影响**：对于把 Hermes 暴露到外部数据源（网页抓取、MCP 服务、用户上传文件）的用户，这是一个重要的安全升级。不意味着完全免疫，但把已知的 Brainworm 攻击向量从"完全没有防御"提升到了"有明确检测和拦截"的水平。强烈建议连接 MCP 服务或做 web research 的用户升级。

---

### 5. 冷启动性能：精准的三层优化

**背景与动机**：Hermes 是一个终端 agent——每次 `hermes` 命令的冷启动延迟直接影响使用体感。与此同时，Codex CLI 的冷启动速度作为竞品参照物，成了项目的隐性 benchmark。在 Termux（Android）上，启动慢的问题尤为突出，2.9 秒的冷启动在移动设备上几乎是不可接受的。

**技术实现要点**：三轮优化叠加：

| 优化点 | 收益 | 机制 |
|--------|------|------|
| 延迟导入 `openai._base_client` | -240ms / 节省 17MB | 把重依赖挪到真正需要时才 import |
| Agent 循环热路径优化 | 每对话减少 47% 函数调用 (399k→213k) | 减少 31 轮对话中的冗余调用栈 |
| 延迟压缩可行性检查 | -170ms ～ -290ms | 从 agent 构造时移到首次需要时 |
| Adaptive subprocess polling | 每次工具调用节省 ~195ms | 自适应轮询替代固定间隔 |
| `hermes --version` 专项优化 | -63%（701ms → 258ms） | 综合 import 懒化 |

Termux 冷启动从 2.9s 降至 0.8s；`hermes --version` 的头对头测试中对 Codex CLI 的胜率从 5/11 升至 6/11。

**开发者视角的影响**：重度用户会直接感受到更流畅的使用体验。对于 Termux 用户，这可能是版本升级最直接的理由。值得注意的是，这些优化是在代码层面通过延迟导入和减少不必要计算实现的，没有任何功能削减。

---

### 6. Bitwarden Secrets Manager：密钥管理的生产级方案

**背景与动机**：Hermes 需要同时管理多个 API key（OpenRouter、Anthropic、xAI、Telegram、Slack……），它们通常存放在 `~/.hermes/.env` 的明文文件里。这对于个人使用是可以接受的，但对于在 VPS、Docker 容器、或共享服务器上运行 Hermes 的用户来说，明文密钥是一个持续的安全风险——尤其是如果有 prompt injection 漏洞被利用。

**技术实现要点**：引入 Bitwarden Secrets Manager（`bws` CLI）作为可选的密钥源：

- `bws` 在首次需要时**懒安装**，不需要手动操作
- 配置一个 `BWS_ACCESS_TOKEN` 启动 token，所有其他 API key 从 Bitwarden vault 拉取
- 默认**覆盖本地 env 变量**（Bitwarden 作为 source of truth）；可通过 `secrets.bitwarden.override_existing: false` 反转
- 支持 EU Cloud 和自托管 Bitwarden 服务器 URL
- 检测到的密钥标注来源（Bitwarden vs 本地 env），便于排查

```yaml
# config.yaml 启用方式
secrets:
  bitwarden:
    enabled: true
    override_existing: true  # Bitwarden 值覆盖本地 .env
    # server_url: https://your.bitwarden.server  # 自托管
```

**开发者视角的影响**：对于在服务器上长期运行 Hermes 的用户，这是第一个真正生产级的密钥管理方案——轮换 key 只需要在 Bitwarden web 界面操作，不需要 SSH 进服务器改文件。对于个人用户，明文 `.env` 继续可用，无需迁移。

---

## 升级注意事项

- **`run_agent.py` 重构**：如果你有直接 import 或 monkey-patch `run_agent.py` 内部函数的自定义脚本或 plugin，需要检查新的模块路径。公开 API（`AIAgent` 上的方法）保持不变；内部实现位置有变化。

- **`session_search` 工具接口变更**：新工具去掉了 `mode` 参数，改为从其他参数自动推断模式。如果你的 skill 或 workflow 里有显式传 `mode=` 的调用，需要更新。

- **xAI OAuth 的 `base_url` 限制**：`xai-oauth` provider 的 inference `base_url` 现在被 pin 到 `x.ai` 源站，无法再通过 `XAI_BASE_URL` 重定向到其他端点。如果你之前有意将 xAI 流量代理到中间层，需要改用 `hermes proxy` 的 xAI upstream 模式。

- **xAI 已退役模型**：`grok-4`、`grok-3`、`grok-code-fast-1` 等在 5 月 15 日退役的模型会在 doctor 检查和 chat 启动时被自动检测，并提示运行 `hermes migrate xai` 迁移配置。

- **Vercel AI Gateway 移除**：v0.15.0 移除了 Vercel AI Gateway 和 Vercel Sandbox provider。如果你在使用这两个 provider，升级前需要先迁移到其他 provider。

- **Docker `--insecure` 绑定行为变更**（注：在 v0.15.1 中修复）：如果直接升级到 v0.15.0，dashboard 在 loopback 模式下可能出现无限 reload 循环。建议直接升级到 v0.15.1 或 v0.15.2。

---

## 一句话总结

Hermes v0.15.0 = 一次架构减债（16k 行核心拆成 14 模块）× 生产级 Kanban Swarm × 4500× 的历史搜索提速 + Brainworm 防御上线，是 Hermes 从"酷炫的开源 demo"走向"可信任的生产 agent 平台"的分水岭版本。

---

*简报生成时间：2026-06-10 · 数据来源：GitHub Releases（NousResearch/hermes-agent v2026.5.28）*
