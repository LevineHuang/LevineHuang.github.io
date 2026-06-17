# OpenClaw 2026.5.12 深度解读

> **项目**：[openclaw/openclaw](https://github.com/openclaw/openclaw)
> **最新正式版**：v2026.5.12 · **发布时间**：2026-05-15 · [Release 页面](https://github.com/openclaw/openclaw/releases/tag/v2026.5.12)
> **上次简报版本**：v2026.5.5（2026-05-06）
> ⚠️ **注意**：当前存在更新的 pre-release 版本 **v2026.5.14-beta.2**（2026-05-16，今日），如需试用可 `npm install -g openclaw@beta`

---

## 这个版本在做什么

v2026.5.12 是自上次简报（v2026.5.5）以来的最新正式版，一周内跨越了六个版本（5.5 → 5.6 → 5.7 → 5.8 → ... → 5.12），发布节奏极快。这个版本有两条主线：一是**瘦身**——把 WhatsApp、Slack、Amazon Bedrock、Anthropic Vertex 等重量级依赖从核心包剥离为按需安装的外部插件，大幅缩减默认安装体积；二是**安全加固**——通过 AI 辅助代码审查（`[AI]` 标注的 PR）批量收紧了 Gateway、浏览器、沙盒、设备配对等多个攻击面。Telegram 的可靠性也经历了一次架构级重构。

---

## 核心变更深度解读

### 1. 核心包瘦身：依赖锥外移，安装从"全量"变"按需"

这是 v2026.5.12 最具长期意义的架构决策。

过去，`npm install -g openclaw` 会把所有渠道适配器（WhatsApp、Slack）、所有云提供商 SDK（Amazon Bedrock、Anthropic Vertex）都打进核心包。对于只用 Telegram + OpenAI 的用户来说，这意味着 GB 级的冗余依赖在每次安装和更新时都要下载，也意味着任何一个重型依赖的安全漏洞都需要发一个核心版本来修复。

v2026.5.12 把这批重型依赖全部外移为独立的 npm 插件包：
- WhatsApp → `@openclaw/whatsapp`（顺带将 Baileys 升级到 `7.0.0-rc11`，解决了 libsignal 依赖的 GitHub tarball 问题）
- Slack → `@openclaw/slack`
- Amazon Bedrock → `@openclaw/bedrock`
- Anthropic Vertex、OpenShell sandbox → 同样外移

安装时不再默认包含，需要什么装什么：
```bash
openclaw plugins install @openclaw/whatsapp
```

对大多数用户来说升级无感，OpenClaw 的 onboarding 向导会在配置对应渠道时自动安装所需插件。但如果你从源码安装且有定制 pnpm 锁文件，注意 pnpm 升级到了 v11，构建命令和工作区 allowlist 有变化。

---

### 2. Telegram 轮询架构重构：从"单线程串行"到"隔离 Worker + 本地队列"

这个修复解决了一个困扰 Telegram 用户已久的诡异问题：当 OpenClaw Gateway 的主事件循环被卡住（比如 agent 在处理一个耗时任务）时，Telegram 的 `getUpdates` 轮询也会跟着停，导致入站消息积压甚至丢失。重启 Gateway 后，消息突然涌入，顺序混乱。

根本原因是 Telegram 轮询和 Gateway 主事件循环跑在同一个线程里，互相阻塞。v2026.5.12 把轮询移入了独立的 Worker 线程，并加入本地消息队列（durable local spool）作为缓冲——即使主循环卡住，轮询继续收消息并写入队列，主循环恢复后再按序消费。

同时修复了两个相关问题：一是 Telegram 轮询活性检测之前会被"有出站 API 调用成功"误导（以为入站也正常），现在改为只用 `getUpdates` 的响应来判断入站轮询是否存活；二是 Telegram bot token 轮换后，旧的长轮询 offset 可能关联到旧 token，导致新 token 接管后静默地跳过了一批消息，现在会丢弃无法与当前 token 关联的旧 offset。

---

### 3. Gateway 安全加固波：AI 辅助的多点收紧

本版本包含大量标注为 `[AI]` 的安全 PR，都来自同一贡献者 @pgondhi987，说明这批修复是通过 AI 代码审查工具批量发现并修复的。几个值得关注的点：

**设备配对需要显式批准**：之前扫码配对（setup-code pairing）可以在未经授权的情况下完成，现在需要 Gateway 管理员显式批准才能建立配对。同理，Control UI 访问需要先完成配对，Browser 控制接口也需要显式设备配对，沙盒 CDP（Chrome DevTools Protocol）中继需要认证后才能访问。

**工具授权继承**：子 agent（delegated sessions）现在会继承父 agent 的工具限制，而不是获得完整工具权限。这意味着你给一个受限 agent 发任务，它的子任务也受同样限制，不会通过委托绕过授权边界。

**可信代理来源校验**：加强了对 Gateway 反向代理来源的校验，防止伪造代理头绕过认证。

这批修复的模式很有意思——AI 审计代码、找出潜在安全边界，然后补上权限检查。对于运营多 agent 或暴露 Gateway 到公网的用户，这次升级后安全边界明显更清晰。

---

### 4. 富内容回复修复：卡片和按钮不再静默消失

这个 bug 影响所有使用交互式回复（Slack 按钮、Discord 组件、WebChat 内嵌控件）的用户。

当 agent 的回复只包含富内容（卡片、按钮、Interactive Block）而不包含纯文本时，OpenClaw 的文本合并器（block-streaming coalescer）会把这些"没有文本内容"的回复判断为空而丢弃，导致用户界面上什么都看不到，但 agent 日志显示回复已发送。

修复了两处：一是让 block-streaming 合并路径也能透传富内容回复；二是让 WebChat 和 TUI 正确路由 Codex `tools.message` 产生的回复（包括仅含富内容的情形）到活跃会话并写入历史。对于构建交互式 agent 工作流（比如用按钮做审批流）的用户，这个修复是必须的。

---

### 5. 配置变更并发安全：从"最后写入赢"到"乐观锁重试"

这个修复很底层，但影响任何同时在多个终端或自动化脚本里操作 OpenClaw 配置的用户。

之前多个 CLI 命令同时修改配置文件时（比如一边 `openclaw channels set`，一边 `openclaw models set`），后者会直接覆盖前者的写入，导致配置项静默丢失。每个命令都自己实现了一套重试逻辑，行为不一致。

v2026.5.12 引入了集中的配置变更序列化层：所有语义配置变更通过统一路径写入，发生并发冲突时自动 rebase（类似 git 的乐观锁重试），而不是覆盖。对于用 cron 或外部脚本自动化 OpenClaw 配置的用户，这个改动让配置操作变得安全。

---

## 升级注意事项

- **pnpm 工作区升级到 v11**：若从源码构建，`pnpm install` 命令和构建 allowlist 有变化，参考最新 `CONTRIBUTING.md`。

- **WhatsApp 外移为独立插件**：`npm install -g openclaw@latest` 后 WhatsApp 不再内置，如果你依赖 WhatsApp 渠道，需要手动运行 `openclaw plugins install @openclaw/whatsapp`，或通过 `openclaw onboard` 向导重新配置（向导会自动安装）。

- **设备配对流程变化**：升级后，旧的未经显式批准的配对记录可能需要重新配对。特别是 Browser 控制和 Control UI 访问，如果之前是隐式信任的，升级后会要求显式配对确认。

- **v2026.5.5 用户注意**：如果你之前按照上一份简报运行了 `openclaw models set openai-codex/gpt-5.5 && openclaw config validate` 来恢复 Codex 路由，v2026.5.12 已进一步修复了相关问题，建议运行 `openclaw doctor` 验证配置状态。

---

## Pre-release 动态

⚠️ **v2026.5.14-beta.2**（今日，2026-05-16）是当前最新版本，包含：
- 依赖重构：根代理通过 `@openclaw/proxyline` 路由，移除 `proxy-agent`、`https-proxy-agent`、`minimatch` 等根级依赖
- Control UI i18n 报告工具（面向本地化贡献者）
- Codex + Gateway 工作流进一步加强
- 消息队列 `/queue steer` 默认行为调整

如需试用：`npm install -g openclaw@beta`

---

## 一句话总结

OpenClaw 2026.5.12 = 核心包瘦身（WhatsApp/Slack/Bedrock 外移为插件）+ Telegram 轮询隔离重构 + AI 批量安全加固（设备配对、工具继承、沙盒鉴权）+ 富内容回复不再静默丢失，距上次正式版不到 10 天。

---

*简报生成时间：2026-05-16 · 数据来源：[GitHub Releases](https://github.com/openclaw/openclaw/releases/tag/v2026.5.12) / [newreleases.io](https://newreleases.io/project/github/openclaw/openclaw/release/v2026.5.12)*
