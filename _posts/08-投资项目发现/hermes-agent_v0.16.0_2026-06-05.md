# Hermes Agent v0.16.0 深度解读

> **项目**：[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
> **版本**：v0.16.0（tag: v2026.6.5）· **发布时间**：2026-06-05 · [Release 页面](https://github.com/NousResearch/hermes-agent/releases/tag/v2026.6.5)

---

## 这个版本在做什么

v0.16.0 的代号是"The Surface Release"——Hermes 第一次真正走出终端，变成一个人人都能用的桌面应用。在此之前，Hermes 是一个极客才愿意折腾的 CLI agent；这一版一周内从零搭出 Electron 原生桌面 App，加上 Web 控制台的全面升级，让运维成本骤降到点击几次即可完成。与此同时，这个版本还在做一件更深层的事：把 Hermes 的"核心资产"（Skills 体系、多模型路由、持久化记忆）向更广的用户和平台开放——无论是首次上手的新人、需要 GUI 的非技术用户，还是在远程服务器上无头运行的企业用户，都能找到合适的入口。

---

## 核心变更深度解读

### 1. Hermes Desktop — 原生桌面 App，而非终端包装

**背景与动机**：Hermes 凭借持久化记忆、自主技能创建和跨平台消息网关，在 CLI 用户中积累了大量口碑，但始终卡在"你得先学会用终端"这道门槛上。188k stars 和 32.4k forks 说明需求巨大，却有大量潜在用户因此望而却步。

**技术实现要点**：新增 `apps/desktop/` 目录，使用 Electron 构建，支持 macOS/Linux/Windows 三端。关键设计在于"桌面端是 Hermes 的 GUI 壳，而非另一个 agent 实现"——底层还是同一套 Python agent 核心，桌面层通过 WebSocket 连接本地或远程 gateway。这意味着：
- 本地模式：GUI + 本地 agent，一体化安装包
- 远程模式：轻量 GUI 连到你自己的服务器，支持 OAuth 或用户名/密码认证

这套架构让"笔记本跑界面，算力和 API key 留在云上"成为官方支持的用法。

```bash
# 安装后直接启动桌面版
hermes   # 自动检测，有 GUI 环境则启动桌面版
# 或者连接远程 gateway
# 在 Settings > Profiles 中配置远程 host + OAuth
```

**开发者视角的影响**：对终端用户无感知变化；对推广 Hermes 给非技术用户的场景意义重大。拖拽文件到对话框、剪贴板图片直接粘贴、Cmd+K 命令面板——这些对 CLI 用户是"当然有"，对新用户却是决定性的易用性门槛。从这版起，推荐朋友试 Hermes 只需要发一个安装包链接。

---

### 2. Web Dashboard 全面升级为管理控制台

**背景与动机**：在此之前，配置 Hermes 的 gateway（Telegram 接入、MCP 服务器开关、webhook 注册）需要 SSH 进去手编 `config.yaml`，这对于在 VPS 上自托管的用户来说是一大痛点，尤其是每次新增消息平台都要重新走一遍手动流程。

**技术实现要点**：Web dashboard 从"会话查看器"演化成了完整的 Admin Panel，新增：
- **Channels 页**：浏览器中直接配置 Telegram/Discord/Slack 等所有消息平台，无需改配置文件
- **MCP 管理**：可视化开/关 MCP 服务器，管理凭证和 webhook
- **System 页**：带"先检查再更新"的 check-before-update 流程 + 一键 Debug Share

与桌面端一样，认证层也做了重构：除了 OAuth，还支持自托管的用户名/密码登录（Option B），方便无法走 OAuth 的内网部署场景。这意味着 Hermes 的 Web dashboard 已具备企业私有化部署的基本条件。

**开发者视角的影响**：自托管 Hermes 的运维成本大幅下降。不再需要记住配置文件里的字段名；新接入一个消息平台从"查文档 → 改文件 → 重启服务"缩短为"在浏览器里点几下"。

---

### 3. 默认 Skills 精简 + `environments:` 相关性门控

**背景与动机**：随着 Hermes 支持的 skill 数量增长，默认加载的 skill 列表越来越臃肿，每次启动都把 kanban、docker、minecraft 等用不上的 skill 塞进 prompt，既增加 token 消耗，又在 `/skills` 面板里制造噪音。这个问题在社区早有反映，尤其是低上下文窗口的模型更是雪上加霜。

**技术实现要点**：本版做了三件事：

1. **彻底移除**：`spotify`（已被原生 Spotify 插件的 7 个工具取代）、`linear`（改用 `hermes mcp install linear`）、若干空分类标记
2. **降级为 optional**：Baoyu 创意集、`dspy`、`minecraft-modpack-server`、`pokemon-player` 等重型/小众 skill——仍可通过 `hermes skills install` 一键安装，但不再默认加载
3. **新增 `environments:` frontmatter 门控**：在 skill 的 YAML 头部声明运行环境（`kanban` / `docker` / `s6`），只有当用户的环境匹配时，这些 skill 才会出现在 index 中；否则静默屏蔽，但仍可显式调用

```yaml
# skill frontmatter 示例
---
name: kanban-worker
environments:
  - kanban
---
```

另外，skill curator 现在也可以清理**内置 skill** 的使用记录，不只是 agent 自动生成的——用不到的内置 skill 也会被建议删除。

**开发者视角的影响**：默认 prompt 更干净，picker 更聚焦，token 消耗下降。对于从不用 kanban 或 Docker backend 的用户，启动体验会明显轻量；对于有特定需求的用户，精准的 `environments:` 匹配反而能让相关 skill 在对的时候出现。

---

### 4. 安全加固：CVE-2026-48710 及 SSRF / 凭证泄露修复

**背景与动机**：Hermes 的 Web dashboard 和 desktop 远程连接特性让它的攻击面扩大——任何能发 HTTP 请求的人都可能尝试触达 gateway。随着用户量暴增（188k stars），成为攻击目标的可能性也在上升。

**技术实现要点**：本版修了一批安全问题：

- **CVE-2026-48710（Starlette BadHost）**：固定依赖到修复版 `starlette ≥1.0.1`，防止 Host 头注入攻击
- **SSRF 脱离事件循环**：URL SSRF 检查从同步路径移到 async 路径的 off-loop 执行，避免阻塞和绕过
- **AWS Bedrock 凭证不再泄入子进程环境**：`BEARER_TOKEN` 从 subprocess 的 env 中剥离，防止工具调用意外继承 API 凭证
- **不可见 Unicode 清理**：在 skill 内容写入前过滤不可见 unicode 字符，防范 prompt injection
- **`bws_cache.json` 纳入文件安全读保护**：防止 agent 意外读取本地密钥缓存文件

这 16 个 security-tagged issue 的集中修复，标志着 Hermes 开始认真对待供应链和 agent 沙箱安全问题。

**开发者视角的影响**：对于将 Hermes 部署在公网的用户（如远程 gateway + OAuth 模式），这批修复是升级的强烈理由。对于只在本地 CLI 使用的用户，SSRF 和 Bedrock 凭证保护同样有实际意义。

---

### 5. `/undo [N]` — 多轮回退，跨平台统一

**背景与动机**：这是一个积压了两年的高票需求（issue #21910）。AI agent 在执行过程中往往会"走偏"——用户意识到问题时，之前的会话上下文已经被污染，只能 `/new` 开一个新会话重来，代价是丢失所有有价值的上下文。

**技术实现要点**：`/undo [N]` 回退最近 N 轮用户输入，并将最后一条消息预填充回输入框，用户可直接修改后重新发送。被撤销的消息不是硬删除而是软删除（标记为 `deleted`），技术上可恢复。关键是这个特性在 CLI、TUI、Telegram/Discord 等消息平台上做了完整实现，而不只是桌面端专属。

```
/undo        # 撤销最近 1 轮
/undo 3      # 撤销最近 3 轮
```

**开发者视角的影响**：agent 工作流中最痛苦的体验之一被消除。尤其在多工具调用的长任务中，`/undo` 配合预填充让"修正方向"成本极低，不再需要牺牲整段上下文。

---

## 升级注意事项

- **Node.js 版本要求提升**：桌面端构建需要 Node ≥20.19 或 ≥22.12。如果你有 CI/CD 流程构建 desktop，需提前升级 Node 版本。
- **Starlette 依赖升级**：若你的部署通过 requirements 文件锁定了 starlette 版本，需确保更新到 ≥1.0.1 以获得 CVE-2026-48710 修复。
- **默认 Skills 变更**：`spotify`、`linear` 等 skill 已从默认集移除。若你的 agent 工作流依赖这些 skill（如通过 cron 任务自动触发），需手动重新安装：`hermes skills install spotify`。
- **Nous Portal 认证方式调整**：旧的 session-key 推断已完全关闭，改为 JWT-only。若使用自定义脚本集成 Nous Portal，需确认认证方式已切换。
- **`environments:` frontmatter**：如果你维护了自定义 skills，可考虑为场景特定的 skill 加上 `environments:` 声明，避免在不相关环境中被加载。

---

## 一句话总结

Hermes v0.16.0 = 原生桌面 App + Web 管理控制台，第一次把"终端黑客的瑞士军刀"变成了普通人也能一键上手的 AI agent，同时以 16 个安全修复和精简 Skills 体系为企业部署扫清了最后的障碍。

---

*简报生成时间：2026-06-10 · 数据来源：GitHub Releases（NousResearch/hermes-agent v2026.6.5）*
