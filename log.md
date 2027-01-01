# Vault 操作日志

> 这是**指针文件**。日志条目不在这里，而在 `Logs/` 目录下，一天一个文件。

Claude 每次修改本库都会在对应日期的文件里追加一条。本文件只说明结构、提供条目模板。

## 结构

```
Logs/
  2026-08-29.md
  2026-08-30.md
  ...
```

一天一个文件，命名 `YYYY-MM-DD.md`。**只追加**：不要重写或重排历史条目。当天文件不存在时，用下面的模板新建。

## 每日文件模板

```markdown
---
type: log
date: YYYY-MM-DD
ai-first: true
---

**HH:MM** - <动作> | <描述>
```

## 条目格式

`**HH:MM** - <动作> | <描述>`

- `HH:MM` 为 24 小时制本地时间
- `<动作>` 是简短的动词标识：`init`、`save`、`create`、`update`、`archive`、`ingest`、`research`、`reconcile`、`health`、`log`
- `<描述>` 写明改动了哪些笔记，已存在的笔记用 `[[wikilink]]` 引用

## 近期日志

- [[Logs/2026-12-31]] - 配置 pstack per-role 模型；`env-local.md` 改名 `.env` 并加入 .gitignore
- [[Logs/2027-01-01]] - 新建 pstack 个人项目落地手册；注册进 index.md；vault_drift 应用 4 项连带计数更新
- [[Logs/2026-12-30]] - 新建 `scripts/vault_drift.py` 治理文档漂移；补齐 41 篇 `draft` 字段；移除卡死整站构建五个月的 `.html` 文件，Pages 首次部署成功；确认 `draft` 不挡附件
- [[Logs/2026-11-01]] - dsh-superagent 深度调研与科普版，移入 `content/posts/self-evolving/`；首次发现 `AI_Agent/` 已移出 `_archive/`
- [[Logs/2026-08-30]] - 补齐 draft 字段；创建 `Projects/` 与自进化智能体写作连载项目笔记
- [[Logs/2026-08-29]] - vault 初始化
