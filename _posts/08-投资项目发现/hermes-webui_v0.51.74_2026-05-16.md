# Hermes WebUI v0.51.74 深度解读

> **项目**：[nesquena/hermes-webui](https://github.com/nesquena/hermes-webui)
> **当前最新版本**：v0.51.74 · **上次简报版本**：v0.44.1（2026-04-10）
> **版本说明**：本项目自 v0.45 起启用 GitHub Releases，每个 PR 对应一个独立 release tag，发布节奏极高（数周内从 v0.44 迭代到 v0.51.74）。本简报覆盖这段时间内的核心演进，聚焦重大批次版本。
> **数据来源**：[GitHub Releases](https://github.com/nesquena/hermes-webui/releases) / CHANGELOG.md / ROADMAP.md

---

## 这段时间发生了什么

这不是一次普通的版本更新，而是一次**项目量级跃升**。从 v0.44 到 v0.51，hermes-webui 完成了从"功能可用的 MVP"到"体系完整的生产级 Web Agent 前端"的转变。Star 数从 42 涨到 3.3k，Fork 从 6 增到 424，测试数量从 595 增至 5000+，代码规模（前端 JS）从约 5k 行扩展到 26k 行。

版本号本身也发生了变化：之前只有 CHANGELOG.md 记录 sprint 版本，现在每个合并的 PR 都会自动触发一个 GitHub Release tag。这种极高频发布模式意味着每天可能有多个 release，但真正有意义的变更发生在"批次版本"（stage-xxx）里，通常一次合并 3～15 个 PR。

---

## 核心变更深度解读

### 1. 多提供商支持体系重建：从 OpenAI-only 到 15+ 家提供商

v0.44 时期，hermes-webui 的模型选择器存在多个已知缺陷（provider 路由错误、自定义提供商识别失败、phantom Custom 分组）。到 v0.50.x，这套体系经过了彻底重建：

现在完整支持 OpenAI、Anthropic、Google、OpenRouter、xAI、GLM（z.ai）、DeepSeek、Mistral、MiniMax、Kimi、OpenCode Go、Nous Portal，以及任何 OpenAI-compatible 自定义端点。模型选择器支持对 Ollama、LM Studio、vLLM 等本地服务器进行实时 `/v1/models` 发现——不再需要手动输入模型名，选择器会自动列出本地已加载的模型。

自定义提供商的路由逻辑从"用 `/` 判断是 OpenRouter 还是本地"改为"先查 `config.yaml → custom_providers`，命中则用对应端点"，解决了 Ollama 和 LM Studio 模型 ID 含斜杠时被误路由的问题。Provider 混合大小写（如 `OpenAI` vs `openai`）导致的模型显示不一致也在 v0.51.x 中修复。

---

### 2. 压缩轮换数据丢失修复：一个潜伏已久的关键 Bug

在 v0.51.x 的某个批次中修复了一个严重问题：上下文压缩（context compaction）与会话轮换同时发生时，压缩后的摘要会被写入错误的位置或被后续轮换覆盖，导致部分历史记录静默丢失。对于长期运行、依赖 hermes-webui 做跨会话工作的用户，这个 bug 会造成记忆丢失——agent 的行为看起来"健忘"但没有任何报错提示。修复引入了压缩操作和会话轮换之间的序列化保证，确保两者不会产生竞争写入。

---

### 3. 工作区会话（Worktree Sessions）：代码协作的基础设施

v0.51.44（Release T）引入了 `POST /api/session/new` 的 `worktree: true` 标志，允许在 git worktree 隔离环境中创建新会话。调用后，WebUI 会通过 Hermes agent 的 `_setup_worktree()` 在 `<repo>/.worktrees/hermes-XXXX` 创建隔离的 git worktree，并在会话对象上持久化 `worktree_path`、`worktree_branch`、`worktree_repo_root`、`worktree_created_at`。

侧边栏对 worktree 会话有专门的视觉标识，并且不会被空会话过滤器隐藏（普通空会话会被自动清理，worktree 会话即使没有消息也保持可见）。

这个功能的意义在于：在 Web UI 里可以方便地为每个实验性任务开一个独立分支环境，agent 的文件操作限定在该 worktree 中，不影响主工作区。首次在某个 repo 中创建 worktree 时，agent 会在 `.gitignore` 里加入 `.worktrees/`，用户会看到一个小的未提交修改——这是已知行为，文档中有说明。

---

### 4. 侧边栏折叠（Fused Sidebar Collapse）：可用性与细节的较量

v0.51.43（Release S）合并了两个社区 PR，实现了桌面侧边栏的折叠功能。表面上看很简单——点击已激活的 rail 图标或按 Cmd/Ctrl+B 即可折叠/展开侧边栏，最大化聊天区域——但这个功能的实现过程暴露了一个值得关注的质量问题。

两个 PR 的合并版本在代码审查中被发现了一个 CSS/JS 断点不一致的缺陷：JS 用 `min-width:641px` 判断是否桌面视口（这是 rail 本身出现的断点），但折叠的 CSS 规则却放在 `@media(min-width:901px)` 块里（从 workspace panel 直接复制过来没有调整）。在 641-900px 的 tablet 视口中，点击折叠会：写入 DOM 状态、更新 `aria-expanded`、持久化到 localStorage，但**侧边栏视觉上仍然展开**。无障碍阅读器会报告"已折叠"，但内容还在；下次视口超过 901px 时又会意外触发折叠。

修复方案是把 CSS 规则移入独立的 `@media(min-width:641px)` 块，并为这个 CSS/JS 断点一致性写了专门的回归测试（`test_css_breakpoint_matches_js_isdesktopwidth`），在 CI 中自动解析两个文件并断言阈值一致。这个测试本身是一个好的工程实践样本：把"两处配置必须保持一致"的约束固化为自动化测试，而不是依靠人工 review。

---

### 5. 测试套件网络隔离：把 161s 测试跑到 95s

v0.51.44 除了功能变更外，还完成了一次测试基础设施加固：测试套件之前会意外发起真实网络请求（botocore 的 EC2 IMDS 探测在 VPS 上会触发 rate limit，将单次测试从 161s 拉长到 600+s），同时测试服务器的凭证清除名单只有 6 个前缀，MEM0、XAI、Mistral、Ollama 等 key 可能泄漏到测试环境。

修复后：`AWS_EC2_METADATA_DISABLED=true` 在 conftest 模块加载时设置，凭证清除扩展到 40+ 前缀，并新增了 9 个对抗性测试验证出站网络隔离确实有效（包括验证 Anthropic IPv6、Amazon IPv4、Google DNS 这几个之前观测到会泄漏的目的地已被阻断）。测试总时间从 161s 降到 95s。

---

## 发布机制的重大变化

hermes-webui 的发布方式在这段时间内发生了根本改变，值得特别说明：

- **之前（v0.44 及以前）**：Sprint 结束后更新 CHANGELOG.md，无 GitHub Release tag，仓库无正式 release，我们只能通过 CHANGELOG.md 获取版本信息
- **现在（v0.45+）**：每个 PR 合并后自动创建 GitHub Release，版本号格式为 `v0.5x.xxx`，Docker 镜像在每次 release 后自动推送到 GHCR

这对监测策略的影响：CHANGELOG.md 依然是内容最丰富的来源（每个批次版本有完整的 PR 摘要），但 GitHub Releases 才是"最新版本号"的权威来源。未来监测此项目应优先使用 GitHub Releases API，CHANGELOG 用于补充内容细节。

---

## 升级注意事项

- **从 CHANGELOG 时代（v0.44 及以前）升级**：推荐用 `git pull` 或重新 `git clone`，自 v0.45 起项目结构有较大变化（`bootstrap.py` 替代了 `start.sh`，新增了 `ctl.sh` daemon 控制脚本，Docker 部署方式也有调整，详见 `docs/docker.md`）。

- **Docker 用户**：自 v0.50.x 起 GHCR 每次 release 自动推送镜像，可用 `docker pull ghcr.io/nesquena/hermes-webui:latest` 获取最新版，不再需要手动构建。

- **测试套件（开发者）**：如果你在 VPS 上运行测试，升级到 v0.51.44+ 后测试时间应该从 600+s 恢复到 ~95s。

---

## 一句话总结

hermes-webui v0.44 → v0.51.74：Star 数 42 → 3.3k，测试数 595 → 5000+，多提供商体系重建，压缩轮换数据丢失修复，worktree 会话隔离上线，发布机制从 CHANGELOG 迁移到每 PR 一个 GitHub Release。

---

*简报生成时间：2026-05-16 · 数据来源：[GitHub Releases](https://github.com/nesquena/hermes-webui/releases) / [ROADMAP.md](https://github.com/nesquena/hermes-webui/blob/master/ROADMAP.md) / newreleases.io*
