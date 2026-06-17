# OpenClaw v2026.5.16-beta.2 深度解读（Beta 版）

> **项目**：[openclaw/openclaw](https://github.com/openclaw/openclaw)
> **最新 Beta**：v2026.5.16-beta.2（pre-release）· **发布时间**：2026-05-16（今日，约2小时前）
> **对应正式版**：v2026.5.12（2026-05-15）
> **安装方式**：`npm install -g openclaw@beta`
> ⚠️ Pre-release 版本，不建议用于生产环境

---

## Beta 轨道在做什么

自正式版 v2026.5.12 发布以来，beta 轨道已经历了 v2026.5.14-beta.1/2、v2026.5.16-beta.1/2 四个版本的迭代，今日（2026-05-16）最新来到 **v2026.5.16-beta.2**。这条 beta 线主要在推进三件事：一是**输入验证的系统性加固**（对所有渠道、媒体路径、配置持久化中的畸形数据统一拦截，防止原始错误泄漏）；二是**WhatsApp 状态反应和 Telegram 并发轮询的功能完善**；三是**xAI SuperGrok OAuth 登录、Telnyx 实时语音、onboarding 多语言本地化**等面向用户的新能力。其中最有架构价值的是：MCP 工具取消信号的真正传播，以及 skill 缓存的精确键控——这两个改动分别解决了"工具无法取消"和"配置变更后缓存未失效"两个长期存在的潜在问题。

---

## 核心变更深度解读

### 1. 输入验证系统性加固：20+ 处畸形数据拦截

v2026.5.14-beta.2 和 v2026.5.16-beta.2 合计对 20+ 个路径进行了统一的畸形输入拦截，所有修复的模式高度一致：在数据进入业务逻辑之前提前 reject，返回受控错误，而不是让原始 parser 错误向上泄漏。

涉及路径包括：
- **Gateway HTTP 路由**：`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`、模型/会话路由等，在路径匹配前不再信任畸形 Host 头，避免路由前的 500 错误
- **媒体处理**：file transfer 的 base64 写入前校验、媒体文件的字节嗅探（不再仅信任 MIME 头，实际嗅探字节判断类型，防止 ZIP/octet-stream 被误当图片处理）
- **多渠道 JSON 响应**：Brave Search、xAI 工具、Firecrawl、Tavily、Nextcloud Talk、Teams、Google Chat、DeepInfra、ComfyUI 等各自在解析失败时返回 provider-owned 错误，而不是泄漏 raw parser 输出
- **配置持久化**：auth profile、cron job state、session store 中的畸形数组/标量值现在在 load 时直接跳过，而不是将其水化成无效的运行时状态

这些修复看起来都是"小补丁"，但背后的逻辑是统一的：OpenClaw 的输入面极宽（20+ 渠道、10+ 提供商、复杂配置文件），任何一处没有防御的解析路径都可能在外部输入异常时变成不可预期的运行时崩溃。这次加固覆盖了大量之前依赖上游服务"总是返回正确格式"的隐式假设。

---

### 2. MCP 工具取消信号真正传播：`AbortSignal` 端到端打通

这个修复解决了一个长期存在但难以察觉的问题：当用户在 OpenClaw 中取消一个正在运行的 MCP 工具调用时，Host 侧的取消信号（`AbortSignal`）并没有真正传递给插件内部的工具执行逻辑——插件会继续运行到完成，然后丢弃结果。

修复路径是：在 `createPluginToolsMcpHandlers().callTool` 中，把 Host 传入的 `AbortSignal` 一路转发到 `plugin.tool.execute()`。这意味着编写了支持 AbortSignal 的插件工具，现在可以真正响应用户取消，而不是成为无法停止的后台任务。

对于运行长时间 MCP 工具调用（比如大型文件处理、长时间浏览器操作）的用户，这个修复让 `/stop` 命令的效果从"停止接受新输出"变成"真正终止工具执行"。

---

### 3. WhatsApp 状态 emoji 反应体系：生命周期可观测化

v2026.5.14-beta.2 为 WhatsApp 引入了与 Telegram、Discord 已有的"状态反应"（Status Reaction）机制对等的支持，让 WhatsApp 消息在 agent 处理的各个阶段自动更新 emoji 状态。

新的 emoji 语义设计得很有意思，明确避免了情绪化表达，改用状态指示器：
- 🧠 thinking（思考中）
- 🛠️ tool（工具调用中）
- 💻 coding（编码中）
- 🌐 web（网络请求中）
- ⏳ stallSoft / ⚠️ stallHard（软/硬卡顿）
- ✅ done / ❌ error（完成/错误）
- 🗜️ compacting（压缩上下文中）

这对使用 WhatsApp 作为主要交互渠道的用户意义很大——之前 agent 运行期间没有任何可见的进度反馈，用户只能等待，不知道 agent 是在处理还是已经卡住。现在可以通过 emoji 反应直观看到当前 agent 处于哪个阶段。

---

### 4. xAI SuperGrok OAuth 登录：订阅用户无需 API Key

v2026.5.16-beta.2 新增了 xAI Grok 的 OAuth 登录支持，让 SuperGrok 订阅用户可以直接通过账号登录使用 xAI 模型和工具（图片生成、TTS、STT），而不需要申请和管理 `XAI_API_KEY`。

这延续了 OpenClaw 一贯的"把订阅变成可用的 API 端点"的策略——和之前对 Claude Pro、ChatGPT Pro（通过 `hermes proxy`）的处理思路一致：让用户用他们已经在付费的东西，而不是被迫去申请开发者 API 账号。配置方式：`openclaw models auth login --provider xai`，完成 OAuth 后 `xai/*` 模型即可使用。

---

### 5. `/queue steer` 默认行为调整：消息如何介入正在运行的 agent

这是一个涉及用户习惯的行为变更，值得注意。

之前，在 agent 运行中途发送消息默认会进入队列（queue），等 agent 当前回合结束后再处理。现在改为默认走 `/queue steer`——即把消息作为"引导指令"注入正在运行的 agent（相当于在 agent 当前回合结束前插入一个方向调整），而不是排到下一轮处理。

如果你习惯让消息排队等候，现在需要显式使用 `/queue followup` 或 `/queue collect`。如果 steering 不可用（比如 agent 处于不可中断的状态），`/steer` 会退化为普通 prompt 继续处理。

这个改动让"我想纠正 agent 当前的方向"变得更自然，但对于依赖消息队列来批量输入的用户可能需要适应一下。

---

### 6. Telegram 并发轮询成熟化：独立 topic、DM、控制命令并行处理

v2026.5.12 引入了 Telegram 隔离 Worker 架构（Skill 隔离轮询），v2026.5.14-beta.2 进一步完善：独立 topic、DM、状态/控制命令现在可以真正并行处理，同时保持同一 lane 内的消息顺序。

同时修复了一个升级顺序 bug：Worker 启动时需要先完成 bot 初始化，再开始消费队列中积压的更新；之前的顺序反了，导致每条积压消息都触发 `Bot not initialized` 报错，消息回复停滞。还修复了 `getMe` 健康检查复用 IPv4 传输（避免 IPv6 故障的机器反复打印探测超时日志）和 Telegram Bot API 请求超时（之前用 grammY 默认的 500 秒超时，现在改为方法感知的有界超时）。

---

### 7. Skill 缓存精确键控：配置变更后不再用到过期缓存

这是一个运行时优化，但也修复了一个潜在的正确性问题。`resolvedSkills`（水化后的 skill 快照）现在以 **重定向后的有效配置** 作为缓存键，而不是原始配置引用。这意味着如果你在运行时改变了影响 skill 加载的配置（比如切换模型、改变 skill 可见性权限），缓存会在配置变更后正确失效，而不是继续服务旧的 skill 集合。同时，缓存本身只跨同一个 Gateway 热启动周期共享，不会跨配置变更持续存在。

---

## 升级注意事项

- **`/queue` 行为变化**：默认行为从"排队等候"改为"引导当前运行"，影响在 agent 运行中途发消息的用户。如需恢复旧行为，使用 `/queue followup`。

- **Ollama 大上下文配置**：如果你给 Ollama 配置了 `contextWindow` 或 `maxTokens`，需要运行 `openclaw doctor --fix` 让它自动将配置写入 `params.num_ctx`——Ollama 新版本不再从请求中自动推断 `num_ctx`，需要显式传入。

- **xAI OAuth 需要 SuperGrok 订阅**：xAI 的 OAuth 登录仅对 SuperGrok 订阅用户有效，免费或 API Key 用户路径不变（继续设置 `XAI_API_KEY`）。

- **macOS launchd 更新路径**：macOS 用户如果发现 Gateway 更新后有 `ai.openclaw.update.*` 的遗留 launchd 任务，运行 `openclaw gateway status --deep` 可以看到，`openclaw doctor --fix` 可以清理。

---

## 一句话总结

OpenClaw v2026.5.16-beta.2（今日）= 20+ 处畸形输入统一拦截 + MCP 取消信号真正传播 + WhatsApp 状态 emoji 体系 + xAI SuperGrok OAuth 登录 + Telegram 并发轮询成熟化，`/queue steer` 成为 mid-turn 消息的默认行为。

---

*简报生成时间：2026-05-16 · 数据来源：[v2026.5.14-beta.2](https://newreleases.io/project/github/openclaw/openclaw/release/v2026.5.14-beta.2) / [v2026.5.16-beta.2](https://newreleases.io/project/github/openclaw/openclaw/release/v2026.5.16-beta.2) on newreleases.io*
