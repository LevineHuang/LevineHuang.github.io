# 公众号 CSS 主题维护说明

本文说明如何为 `lvjun-post-to-wechat` 新增或修改 Markdown → 微信公众号 HTML 的 CSS 主题。

## 主题运行位置

主题文件由 `baoyu-md` 在 Markdown 转 HTML 阶段读取。发布到微信前，CSS 会被内联到 HTML 元素上，因此主题最终会随文章内容一起进入公众号草稿。

主题目录有两份：

```text
scripts/node_modules/baoyu-md/dist/themes/
scripts/node_modules/baoyu-md/src/themes/
```

实际运行时优先使用 `dist/themes/`。为了避免后续调试或源码运行时不一致，新增或修改主题时应同时更新 `dist/themes/` 和 `src/themes/` 中的同名 CSS 文件。

## 当前主题

内置主题：

```text
default
grace
simple
modern
```

Lvjun 自定义主题：

```text
quantum-ledger
editorial-signal
```

使用方式：

```bash
npx -y bun .agents/skills/lvjun-post-to-wechat/scripts/wechat-api.ts \
  content/posts/self-evolving/4_harnessX.md \
  --theme editorial-signal \
  --author "黄绿君" \
  --cover _archive/imgs/evolution-agent.png
```

也可以写入配置，作为默认主题：

```yaml
default_theme: editorial-signal
```

## 新增一套主题

1. 选择一个小写短横线命名，例如：

```text
ai-lab-notes
```

2. 新增两份同名 CSS：

```text
scripts/node_modules/baoyu-md/dist/themes/ai-lab-notes.css
scripts/node_modules/baoyu-md/src/themes/ai-lab-notes.css
```

3. 从已有主题复制起步，推荐：

```text
editorial-signal.css
```

它更适合长文阅读，样式也比较完整。技术报告类可以从 `quantum-ledger.css` 起步。

4. 更新文档中的主题列表：

```text
SKILL.md
references/article-posting.md
references/config/first-time-setup.md
```

命令帮助文本也要同步更新：

```text
scripts/md-to-wechat.ts
scripts/wechat-api.ts
scripts/wechat-article.ts
```

目前 `baoyu-md` 会自动扫描 `themes/*.css`，所以通常不需要修改 `themes.ts`。

## 修改已有主题

优先修改这几组选择器：

```css
h1
h2
h3
p
blockquote
strong
codespan,
code.codespan
pre.code__pre,
.hljs.code__pre
table
img
.katex-inline
.katex-block
hr
a
```

常见调整目标：

| 目标 | 推荐修改 |
|------|----------|
| 文章更像杂志 | 调整 `p` 的 `line-height`、`margin`、正文颜色 |
| 标题更有科技感 | 调整 `h2` 的 `background: linear-gradient(...)`、`border-left`、`box-shadow` |
| 更克制 | 降低渐变透明度，减少阴影 |
| 公式更舒服 | 调整 `.katex-inline` 的 `vertical-align`，调整 `.katex-block` 的 `padding` 和边框 |
| 代码更清晰 | 调整 `codespan`、`pre.code__pre` 的背景、边框和字体 |

## 公众号兼容原则

微信公众号编辑器会清洗部分 HTML/CSS。主题 CSS 应尽量遵守：

- 使用简单选择器，少用复杂层级。
- 不依赖动画、伪元素、外部字体、外部 CSS。
- 渐变可以用，但保持在 `background` 或 `border` 附近。
- 避免 `position: fixed`、复杂 `transform`、大面积滤镜。
- 避免过大的阴影和圆角，容易显得像卡片堆叠。
- 不要只改一种颜色的深浅，主题会显得单调。
- 中文正文不要设置过大的 `letter-spacing`，否则移动端阅读会散。

推荐渐变写法：

```css
h2 {
  background: linear-gradient(
    105deg,
    rgba(15, 159, 143, 0.11),
    rgba(255, 255, 255, 0.98) 54%,
    rgba(148, 163, 184, 0.12)
  );
}

hr {
  height: 2px;
  border: 0;
  background: linear-gradient(
    90deg,
    rgba(255, 255, 255, 0),
    rgba(15, 159, 143, 0.28),
    rgba(255, 255, 255, 0)
  );
}
```

## 预览与验证

只预览，不发布：

```bash
npx -y bun .agents/skills/lvjun-post-to-wechat/scripts/md-to-wechat.ts \
  content/posts/self-evolving/4_harnessX.md \
  --theme editorial-signal \
  --color '#0f9f8f'
```

输出里会给出 `htmlPath`。打开这个 HTML 可以检查排版。注意：直接用 `md-to-wechat.ts` 预览时，正文图片可能仍是 `WECHATIMGPH_N` 占位符，这是正常的；API 发布时会自动上传并替换成微信图片 URL。

更接近 API 发布链路的干跑：

```bash
npx -y bun .agents/skills/lvjun-post-to-wechat/scripts/wechat-api.ts \
  content/posts/self-evolving/4_harnessX.md \
  --theme editorial-signal \
  --author "黄绿君" \
  --cover _archive/imgs/evolution.jpg \
  --dry-run
```

验证主题是否生效：

```bash
rg -n "linear-gradient|katex-inline|katex-block" /path/to/generated/temp-article.html
```

验证 skill 结构：

```bash
uv run --with pyyaml python /Users/enowa/.codex/skills/.system/skill-creator/scripts/quick_validate.py \
  .agents/skills/lvjun-post-to-wechat
```

运行脚本测试：

```bash
npx -y bun test
```

执行目录：

```text
.agents/skills/lvjun-post-to-wechat/scripts
```

## 发布前检查清单

- `dist/themes/<theme>.css` 已更新。
- `src/themes/<theme>.css` 已同步。
- `SKILL.md` 和相关 reference 已列出新主题。
- `md-to-wechat.ts`、`wechat-api.ts`、`wechat-article.ts` 的帮助文本已更新。
- 用真实文章渲染过一次。
- 数学公式仍显示为 SVG。
- 渐变样式已内联到生成 HTML。
- 没有出现明显文字溢出、标题遮挡、图片过宽。
- 发布命令明确传入 `--theme <theme>`，或配置了 `default_theme`。

## 常见问题

### 主题文件存在，但命令报 `Missing theme CSS`

优先检查是否放在了运行时目录：

```text
scripts/node_modules/baoyu-md/dist/themes/
```

只放到 `src/themes/` 不够。

### 改了 CSS，但发布效果没变

检查命令是否仍然传了旧主题：

```bash
--theme grace
```

命令行参数优先级高于 `EXTEND.md` 里的 `default_theme`。

### 渐变在公众号里变弱或消失

这是微信编辑器清洗或兼容差异导致的。降低复杂度，保留简单 `linear-gradient(...)`，不要依赖伪元素或背景叠层。

### 公式样式异常

检查 `.katex-inline` 和 `.katex-block`。不要给 SVG 设置固定高度；只调整外层容器的间距、背景、边框。

