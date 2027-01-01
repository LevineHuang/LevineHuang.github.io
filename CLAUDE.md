# CLAUDE.md

本仓库同时是 **Obsidian vault** 和**会自动部署的 Hugo 站点**。

- 完整操作手册：`_CLAUDE.md`（AI-first 规则、目录地图、命名与 frontmatter 约定、传播规则）
- 导航目录：`index.md`（614 篇笔记的分组清单，**先读它**，比全库搜索更快更省）
- 操作日志：`log.md` -> `Logs/YYYY-MM-DD.md`（每次修改本库都要追加一条）

## 硬约束（每个会话都适用）

**发布风险 - vault 根目录就是站点根目录**
- `content/posts/**` 会随推送 `master` 自动部署到公网（`.github/workflows/hugo.yml`）。**写入前必须询问。**
- 绝不把 `draft: true` 改为 `false`，那是一次发布行为。
- 绝不 `git push`，推送 `master` 会部署线上站点。
- `_archive/**` 不会被 Hugo 构建，新知识笔记默认写这里。
- **`draft: true` 只挡文章，不挡附件。** Hugo 的 `draft` 控制页面渲染；`content/` 下的非页面文件（图片、PDF、pptx 等）一律按静态资源原样拷贝，与 draft 无关，可按 URL 直接取得。现状：全站 214 个此类文件已公开，其中 `posts/AI_Agent/` 151 个（该目录 90 篇文章页因 draft 全部隐藏，附件却在）。**往 `content/` 搬带附件的笔记 = 一次附件发布，`draft` 救不了。**2026-12-30 经库主确认接受这一暴露面（无链接指向、仓库本就公开），不作改动。
- **`content/posts/` 当前 draft 状态：`draft: true` 160 篇 / `draft: false` 16 篇 / 缺字段 0 篇。**Hugo 默认 `draft=false`，**缺字段即会发布**，新增文章必须显式标注。那 16 篇 `draft: false` 一旦推送 `master` 即公开 - 提交前逐篇确认发布意图。

**扫描与搜索**
- 排除 `.agents/`（609 个 md，是 skill 定义不是笔记）、`_posts的副本/`（130 个 md，Jekyll 备份）、`public/`、`themes/`、`resources/`，否则会淹没结果集。
- 统计 md 数量用 `find -type f`：`_archive/B03-商业化/AIGC-文章.md` 是**目录**（名字带 `.md` 后缀），直接读取该路径会报错。
- 全库 7 个重名 basename、涉及 15 个文件，只写裸 basename 会解析到错误文件。完整清单见 `index.md` 附录，这些必须用完整路径。

**文档漂移 - 哪些自己改，哪些必须问**
- 发现本文件 / `_CLAUDE.md` / `index.md` 的陈述与仓库现状不符时，**先跑 `python3 scripts/vault_drift.py --check`**，不要手改。
- 判据：这条陈述能否由脚本从仓库现状**重算出唯一答案**？能 -> `autoupdate`（`--apply` 自动改，不必问）；不能且涉及发布 / 删除 / 改写既有笔记 -> `ask`（只报不改，必须问）；其余 -> `log`。
- 脚本不存基线，每次从文件系统重算，所以它自己不会漂移。**用它的结论前先抽样核对** - 已知盲区见 `_CLAUDE.md` 第 0.6 节。
- 本文件的笔记总数、draft 计数、重名 basename 统计均由脚本托管，**不要手动改这三处数字**。
- 同一条命令还会**跑一次真实 Hugo 构建**（输出到临时目录，不碰 `public/`）并核对最近一次 Pages 部署结论。构建失败或部署失败归 `ask`，脚本不自己修。
  缘由：2026-07-12 至 2026-12-30，`content/` 下一个 `.html` 文件卡死整站构建，Pages 连续四次 failure，**五个月没人发现**。

**Shell**
- 循环一律 null 分隔（`find -print0` / `read -r -d ''`），所有变量加引号：文件名含空格、中文和括号，朴素的 `for f in $(find ...)` 一定会出错。

**语言**
- 写入本库的内容尽量用中文，专业术语（Transformer、RLHF、MLOps、frontmatter、Agent、Harness、Skill 等）保留英文。

**已知的未提交状态**
- **无。**（2026-12-31 核实：未跟踪 0 项、未 stage 删除 0 项。）
- 原 `_archive/03-大模型/AI Agent/`（后改名 `AI_Agent/`）的 90 篇已于 `82c6c1e` 移入 `content/posts/AI_Agent/`，**删除与新增落在同一提交**，移动历史完整；全部 `draft: true`，故 90 个文章页均不构建（但该目录 151 个附件仍公开，见上）。此事已了结，**不要再按"大批删除待清理"处理**。
- 经验留存：日后再做跨目录搬迁，删除与新增**必须一起 stage**，否则 git 记成「删一批 + 加一批」，移动历史丢失。

详见 `_CLAUDE.md`。
