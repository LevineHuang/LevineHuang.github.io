# CLAUDE.md

本仓库同时是 **Obsidian vault** 和**会自动部署的 Hugo 站点**。

- 完整操作手册：`_CLAUDE.md`（AI-first 规则、目录地图、命名与 frontmatter 约定、传播规则）
- 导航目录：`index.md`（633 篇笔记的分组清单，**先读它**，比全库搜索更快更省）
- 操作日志：`log.md` -> `Logs/YYYY-MM-DD.md`（每次修改本库都要追加一条）

## 硬约束（每个会话都适用）

**发布风险 - vault 根目录就是站点根目录**
- `content/posts/**` 会随推送 `master` 自动部署到公网（`.github/workflows/hugo.yml`）。**写入前必须询问。**
- 绝不把 `draft: true` 改为 `false`，那是一次发布行为。
- 绝不 `git push`，推送 `master` 会部署线上站点。
- `_archive/**` 不会被 Hugo 构建，新知识笔记默认写这里。
- **26/42 篇 `content/posts/` 文章缺 `draft:` 字段。Hugo 默认 `draft=false`，缺字段即会发布。**`content/posts/06-OPC/` 三篇甚至完全没有 frontmatter。提交前必须逐篇确认发布意图。

**扫描与搜索**
- 排除 `.agents/`（609 个 md，是 skill 定义不是笔记）、`_posts的副本/`（130 个 md，Jekyll 备份）、`public/`、`themes/`、`resources/`，否则会淹没结果集。
- 统计 md 数量用 `find -type f`：`_archive/B03-商业化/AIGC-文章.md` 是**目录**（名字带 `.md` 后缀），直接读取该路径会报错。
- 全库 23 个重名 basename、涉及 59 个文件，只写裸 basename 会解析到错误文件。完整清单见 `index.md` 附录，这些必须用完整路径。

**Shell**
- 循环一律 null 分隔（`find -print0` / `read -r -d ''`），所有变量加引号：文件名含空格、中文和括号，朴素的 `for f in $(find ...)` 一定会出错。

**语言**
- 写入本库的内容尽量用中文，专业术语（Transformer、RLHF、MLOps、frontmatter、Agent、Harness、Skill 等）保留英文。

**已知的未提交状态**
- `_archive/03-大模型/AI Agent/` 已改名为 `AI_Agent/` 但未 stage，git 显示 240 个删除 + 未跟踪目录。不要"清理"这些删除记录，两边一起 stage 才能保留历史。

详见 `_CLAUDE.md`。
