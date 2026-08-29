import os from "node:os";
import path from "node:path";
import process from "node:process";

import {
  CdpConnection,
  findChromeExecutable,
  getFreePort,
  gracefulKillChrome,
  launchChrome,
  openPageSession,
  resolveSharedChromeProfileDir,
  waitForChromeDebugPort,
} from "baoyu-chrome-cdp";

interface MathToken {
  id: string;
  tex: string;
  display: boolean;
  raw: string;
}

interface MathRenderOptions {
  enabled?: boolean;
  onError?: (error: unknown) => void;
}

const INLINE_CODE_RE = /(`+)([\s\S]*?)\1/g;
const BLOCK_START_RE = /^\s{0,3}(\$\$|\\\[)\s*$/;

function mathEnabled(options?: MathRenderOptions): boolean {
  if (options?.enabled === false) return false;
  const value = process.env.WECHAT_MATH_RENDER?.trim().toLowerCase();
  return value !== "0" && value !== "false" && value !== "off";
}

function makePlaceholder(index: number): string {
  return `LVMATHSVG_${index}_END`;
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function splitInlineCode(line: string): Array<{ text: string; code: boolean }> {
  const parts: Array<{ text: string; code: boolean }> = [];
  let lastIndex = 0;
  for (const match of line.matchAll(INLINE_CODE_RE)) {
    if (match.index === undefined) continue;
    if (match.index > lastIndex) {
      parts.push({ text: line.slice(lastIndex, match.index), code: false });
    }
    parts.push({ text: match[0], code: true });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < line.length) {
    parts.push({ text: line.slice(lastIndex), code: false });
  }
  return parts.length ? parts : [{ text: line, code: false }];
}

function replaceInlineMath(text: string, tokens: MathToken[]): string {
  let out = "";
  let i = 0;

  while (i < text.length) {
    if (text.startsWith("\\(", i)) {
      const end = text.indexOf("\\)", i + 2);
      if (end !== -1) {
        const tex = text.slice(i + 2, end).trim();
        if (tex) {
          const id = makePlaceholder(tokens.length);
          tokens.push({ id, tex, display: false, raw: text.slice(i, end + 2) });
          out += id;
          i = end + 2;
          continue;
        }
      }
    }

    if (text.startsWith("$$", i)) {
      const end = text.indexOf("$$", i + 2);
      if (end !== -1) {
        const tex = text.slice(i + 2, end).trim();
        if (tex) {
          const id = makePlaceholder(tokens.length);
          tokens.push({ id, tex, display: true, raw: text.slice(i, end + 2) });
          out += id;
          i = end + 2;
          continue;
        }
      }
    }

    if (text[i] === "$" && text[i + 1] !== "$") {
      const end = text.indexOf("$", i + 1);
      if (end !== -1) {
        const tex = text.slice(i + 1, end).trim();
        if (tex && !/\s$/.test(text.slice(i + 1, end))) {
          const id = makePlaceholder(tokens.length);
          tokens.push({ id, tex, display: false, raw: text.slice(i, end + 1) });
          out += id;
          i = end + 1;
          continue;
        }
      }
    }

    out += text[i];
    i++;
  }

  return out;
}

function collectMath(markdown: string): { markdown: string; tokens: MathToken[] } {
  const tokens: MathToken[] = [];
  const lines = markdown.split(/\r?\n/);
  const out: string[] = [];
  let inFence = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      out.push(line);
      continue;
    }

    if (inFence) {
      out.push(line);
      continue;
    }

    const blockStart = line.match(BLOCK_START_RE);
    if (blockStart) {
      const opener = blockStart[1]!;
      const closer = opener === "$$" ? "$$" : "\\]";
      const body: string[] = [];
      let foundEnd = false;
      const closeRe = new RegExp(`^\\s{0,3}${escapeRegex(closer)}\\s*$`);
      for (let j = i + 1; j < lines.length; j++) {
        if (closeRe.test(lines[j]!)) {
          i = j;
          foundEnd = true;
          break;
        }
        body.push(lines[j]!);
      }
      if (foundEnd) {
        const tex = body.join("\n").trim();
        if (tex) {
          const id = makePlaceholder(tokens.length);
          tokens.push({ id, tex, display: true, raw: `${opener}\n${body.join("\n")}\n${closer}` });
          out.push("");
          out.push(id);
          out.push("");
          continue;
        }
      }
    }

    const parts = splitInlineCode(line).map((part) =>
      part.code ? part.text : replaceInlineMath(part.text, tokens),
    );
    out.push(parts.join(""));
  }

  return { markdown: out.join("\n"), tokens };
}

function chromeExecutable(): string {
  const chromePath = findChromeExecutable({
    envNames: ["WECHAT_MATH_CHROME_PATH", "WECHAT_BROWSER_CHROME_PATH", "CHROME_PATH"],
    candidates: {
      darwin: [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
      ],
      win32: [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
      ],
      default: ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"],
    },
  });
  if (!chromePath) {
    throw new Error("Chrome not found for math rendering. Set WECHAT_MATH_RENDER=0 to skip math SVG rendering.");
  }
  return chromePath;
}

async function renderMathSvgs(tokens: MathToken[]): Promise<Map<string, string>> {
  if (tokens.length === 0) return new Map();

  const port = await getFreePort("WECHAT_MATH_CDP_PORT");
  const profileDir = path.join(
    resolveSharedChromeProfileDir({
      appDataDirName: "lvjun-post-to-wechat",
      profileDirName: "math-chrome-profile",
    }),
    String(process.pid),
  );
  const chrome = await launchChrome({
    chromePath: chromeExecutable(),
    port,
    profileDir,
    headless: true,
    url: "about:blank",
    extraArgs: ["--disable-gpu", "--disable-dev-shm-usage"],
  });

  let cdp: CdpConnection | undefined;
  try {
    const wsUrl = await waitForChromeDebugPort(port, 20_000, { includeLastError: true });
    cdp = await CdpConnection.connect(wsUrl, 20_000, { defaultTimeoutMs: 30_000 });
    const session = await openPageSession({
      cdp,
      url: "about:blank",
      reusing: true,
      enablePage: true,
      enableRuntime: true,
      matchTarget: (target) => target.type === "page",
    });

    const html = `<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <script>
    window.MathJax = {
      options: { enableMenu: false },
      startup: { typeset: false },
      svg: { fontCache: "none" }
    };
  </script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
</head>
<body></body>
</html>`;
    await cdp.send("Page.navigate", { url: `data:text/html;charset=utf-8,${encodeURIComponent(html)}` }, { sessionId: session.sessionId });
    const start = Date.now();
    while (Date.now() - start < 30_000) {
      const ready = await cdp.send<{ result: { value?: boolean }; exceptionDetails?: unknown }>("Runtime.evaluate", {
        expression: "Boolean(window.MathJax && window.MathJax.tex2svg)",
        returnByValue: true,
      }, { sessionId: session.sessionId, timeoutMs: 5_000 });
      if (ready.exceptionDetails) {
        throw new Error("MathJax readiness check failed");
      }
      if (ready.result.value) break;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }

    const ready = await cdp.send<{ result: { value?: boolean }; exceptionDetails?: unknown }>("Runtime.evaluate", {
      expression: "Boolean(window.MathJax && window.MathJax.tex2svg)",
      returnByValue: true,
    }, { sessionId: session.sessionId, timeoutMs: 5_000 });
    if (!ready.result.value) {
      throw new Error("MathJax did not load within 30s");
    }

    const expression = `
      (() => {
        const tokens = ${JSON.stringify(tokens)};
        const rendered = {};
        for (const token of tokens) {
          window.MathJax.texReset();
          const container = window.MathJax.tex2svg(token.tex, { display: token.display });
          const svg = container.firstElementChild;
          const width = svg.style.minWidth || svg.getAttribute("width");
          svg.removeAttribute("width");
          svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
          svg.setAttribute("role", "img");
          svg.setAttribute("aria-label", "公式");
          svg.style.display = "initial";
          svg.style.flexShrink = "0";
          svg.style.setProperty("max-width", "300vw", "important");
          if (width) svg.style.width = width;
          if (token.display) {
            svg.style.maxWidth = "100%";
            rendered[token.id] = '<section class="katex-block" style="text-align:center;overflow-x:auto;margin:1em 0;">' + svg.outerHTML + '</section>';
          } else {
            rendered[token.id] = '<span class="katex-inline">' + svg.outerHTML + '</span>';
          }
        }
        return rendered;
      })()
    `;
    const result = await cdp.send<{
      result: { value?: Record<string, string> };
      exceptionDetails?: { text?: string; exception?: { description?: string } };
    }>("Runtime.evaluate", {
      expression,
      returnByValue: true,
    }, { sessionId: session.sessionId, timeoutMs: 60_000 });
    if (result.exceptionDetails) {
      throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text ?? "MathJax render failed");
    }

    return new Map(Object.entries(result.result.value ?? {}));
  } finally {
    cdp?.close();
    await gracefulKillChrome(chrome, port);
    await fsRm(profileDir);
  }
}

async function fsRm(target: string): Promise<void> {
  try {
    const fs = await import("node:fs/promises");
    await fs.rm(target, { force: true, recursive: true });
  } catch {
    const fallback = path.join(os.tmpdir(), path.basename(target));
    if (fallback === target) return;
  }
}

export async function renderMathInMarkdown(
  markdown: string,
  options?: MathRenderOptions,
): Promise<{ markdown: string; count: number }> {
  if (!mathEnabled(options)) {
    return { markdown, count: 0 };
  }

  const collected = collectMath(markdown);
  if (collected.tokens.length === 0) {
    return { markdown, count: 0 };
  }

  try {
    const rendered = await renderMathSvgs(collected.tokens);
    let nextMarkdown = collected.markdown;
    for (const token of collected.tokens) {
      nextMarkdown = nextMarkdown.replaceAll(token.id, rendered.get(token.id) ?? token.raw);
    }
    return { markdown: nextMarkdown, count: rendered.size };
  } catch (error) {
    options?.onError?.(error);
    return { markdown, count: 0 };
  }
}
