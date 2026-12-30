#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vault_drift.py - 检测并修复"文档陈述 vs 仓库现状"的漂移。

与 obsidian-second-brain 的 vault_health.py 不重叠：
  vault_health.py  查笔记本身的质量（缺 frontmatter、孤儿、重名、空目录……）
  vault_drift.py   查 _CLAUDE.md / index.md 对仓库说的话还对不对

分类规则（唯一判据）：
  这条陈述能不能由本脚本从仓库现状重算出唯一答案？
    能                                   -> autoupdate  自主更新，不询问
    不能，且涉及发布/删除/改写既有笔记   -> ask         只报不改，必须问人
    其余                                 -> log         只记日志，等累积

设计要点：**不存任何基线**。每次都从文件系统重算，所以这个脚本自身不会漂移。

用法：
  python3 scripts/vault_drift.py --check          # 只报告，有 autoupdate 项则退出码 1
  python3 scripts/vault_drift.py --apply          # 修 autoupdate 项，然后自验证
  python3 scripts/vault_drift.py --check --json   # 机器可读
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 永远排除：非笔记内容，扫进来会淹没结果集（见 CLAUDE.md 硬约束）
HARD_EXCLUDE = {
    ".git", ".github", ".obsidian", "public", "resources", "node_modules",
    "themes", "archetypes", ".agents", ".baoyu-skills", "_posts的副本",
    "assets", "images", "img", "static", "fonts", "data", "i18n", "layouts",
    "scripts",
}

AUTOUPDATE, ASK, LOG = "autoupdate", "ask", "log"


def load_excludes():
    cfg = os.path.join(ROOT, ".vault-config.json")
    ex = set(HARD_EXCLUDE)
    if os.path.isfile(cfg):
        try:
            d = json.load(io.open(cfg, encoding="utf-8"))
            for k in ("exclude-dirs", "exclude-paths"):
                for v in d.get(k, []):
                    ex.add(v.strip("/").split("/")[0])
        except Exception:
            pass
    return ex


EXCLUDE = load_excludes()


# ---------------------------------------------------------------- ground truth

def md_files_shallow(relpath):
    """某目录下**直接**包含的 .md 文件数。
    注意 _archive/B03-商业化/AIGC-文章.md 是目录（名字带 .md），必须 is_file() 过滤。"""
    p = os.path.join(ROOT, relpath)
    if not os.path.isdir(p):
        return None
    n = 0
    with os.scandir(p) as it:
        for e in it:
            if e.name.endswith(".md") and e.is_file():
                n += 1
    return n


def md_files_recursive(relpath):
    p = os.path.join(ROOT, relpath)
    if not os.path.isdir(p):
        return None
    n = 0
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE and not d.startswith(".")]
        for f in filenames:
            if f.endswith(".md") and os.path.isfile(os.path.join(dirpath, f)):
                n += 1
    return n


def all_notes():
    """全库笔记路径（相对 ROOT），按顶层区域分组。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        parts = [] if rel == "." else rel.split(os.sep)
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE and not d.startswith(".")]
        if parts and parts[0] in EXCLUDE:
            dirnames[:] = []
            continue
        for f in filenames:
            if f.endswith(".md") and os.path.isfile(os.path.join(dirpath, f)):
                out.append(os.path.normpath(os.path.join(rel, f)) if rel != "." else f)
    return out


def has_frontmatter(path):
    try:
        with io.open(os.path.join(ROOT, path), encoding="utf-8") as fh:
            return fh.readline().rstrip("\n") == "---"
    except Exception:
        return False


def read_frontmatter(path):
    try:
        s = io.open(os.path.join(ROOT, path), encoding="utf-8").read()
    except Exception:
        return None
    if not s.startswith("---\n"):
        return None
    end = s.find("\n---", 4)
    return s[4:end] if end != -1 else None


# ------------------------------------------------------------------- 检查项

def _index_sections():
    """切出 index.md 的每个 `### `path`` 段：标题行、路径、段内条目、段内 wikilink。"""
    lines = io.open(os.path.join(ROOT, "index.md"), encoding="utf-8").read().split("\n")
    secs, cur = [], None
    for i, line in enumerate(lines):
        m = re.match(r"^### `([^`]+)`(.*)$", line)
        if m:
            cur = dict(line_no=i + 1, idx=i, raw=line, path=m.group(1).strip("/"),
                       tail=m.group(2), entries=0, links=[],
                       catchall=("\u5176\u4ed6" in m.group(2)))
            secs.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("## "):
            cur = None
            continue
        if re.match(r"^\s*-\s*\[\[", line):
            cur["entries"] += 1
        for lm in re.finditer(r"\[\[([^\]|]+)", line):
            cur["links"].append(lm.group(1).strip())
    return secs


def check_index_headings(findings):
    """index.md 标题里的「N 篇」= **本段收录的条目数**（不是目录文件数）。

    这个区分是抽样核对出来的：index.md 是一份目录（catalog），
    `### `_archive/` 其他技术小类（13 篇）` 这种汇总段收的是跨目录的笔记，
    按目录文件数去比会把 13 改成 2，等于毁掉正确信息。
    另有 `_archive/B03-商业化/AIGC-文章.md` 是**名字带 .md 的目录**，内含 9 篇真文件。
    所以：改数字 = 机械活（autoupdate），补条目 = 判断活（log）。
    """
    for sec in _index_sections():
        if not os.path.isdir(os.path.join(ROOT, sec["path"])) and not sec["catchall"]:
            findings.append(dict(
                cls=ASK, check="index-heading-path", file="index.md", line=sec["line_no"],
                what="index.md \u7684\u7ae0\u8282\u6807\u9898\u6307\u5411\u4e00\u4e2a\u4e0d\u5b58\u5728\u7684\u76ee\u5f55",
                claimed=sec["path"], actual="\u76ee\u5f55\u4e0d\u5b58\u5728",
                note="\u76ee\u5f55\u6d88\u5931\u53ef\u80fd\u662f\u79fb\u52a8\u3001\u6539\u540d\u6216\u5220\u9664\u3002\u6539\u6807\u9898\u524d\u8981\u5148\u641e\u6e05\u695a\u7b14\u8bb0\u53bb\u54ea\u4e86 - \u5c5e\u4e8e\u6539\u5199\u65e2\u6709\u7ed3\u6784\uff0c\u5fc5\u987b\u95ee\u4eba\u3002"))

        nums = re.findall(r"(\d+)\s*\u7bc7", sec["tail"])
        if len(nums) != 1:
            findings.append(dict(
                cls=LOG, check="index-heading-count-ambiguous", file="index.md", line=sec["line_no"],
                what="\u6807\u9898\u91cc\u7684\u7bc7\u6570\u5199\u6cd5\u65e0\u6cd5\u552f\u4e00\u89e3\u6790", claimed=sec["tail"].strip(), actual="",
                note="\u51fa\u73b0 0 \u4e2a\u6216\u591a\u4e2a'N \u7bc7'\uff0c\u811a\u672c\u4e0d\u731c\u3002"))
            continue

        claimed, listed = int(nums[0]), sec["entries"]

        # (1) 机械活：标题数字 vs 段内实际条目数
        if claimed != listed:
            old_tok = nums[0] + " \u7bc7" if (nums[0] + " \u7bc7") in sec["raw"] else nums[0] + "\u7bc7"
            new_tok = (str(listed) + " \u7bc7") if " " in old_tok else (str(listed) + "\u7bc7")
            findings.append(dict(
                cls=AUTOUPDATE, check="index-heading-count", file="index.md", line=sec["line_no"],
                what="\u6807\u9898\u7684\u7bc7\u6570\u4e0e\u672c\u6bb5\u5b9e\u9645\u6536\u5f55\u6761\u6570\u4e0d\u7b26",
                claimed=claimed, actual=listed,
                fix_old=sec["raw"], fix_new=sec["raw"].replace(old_tok, new_tok, 1)))

        # (2) 判断活：目录里有笔记没被收录 / 收录了已不存在的
        if sec["catchall"]:
            continue
        on_disk = md_files_shallow(sec["path"])
        if on_disk is None:
            continue
        qualified = [l for l in sec["links"] if "/" in l]
        if qualified and not all(l.startswith(sec["path"] + "/") for l in qualified):
            continue  # 段内链接指向别处，已由 link-mismatch 报告
        if on_disk != listed:
            findings.append(dict(
                cls=LOG, check="index-coverage", file="index.md", line=sec["line_no"],
                what="\u76ee\u5f55\u5b9e\u9645\u7bc7\u6570\u4e0e\u76ee\u5f55\u6536\u5f55\u6761\u6570\u4e0d\u7b26",
                claimed="\u6536\u5f55 %d \u6761" % listed, actual="\u76ee\u5f55\u4e0b %d \u7bc7" % on_disk,
                note="\u8865\u6761\u76ee\u8981\u5199\u6bcf\u7bc7\u7684\u4e00\u53e5\u8bdd\u63cf\u8ff0\uff0c\u811a\u672c\u7f16\u4e0d\u51fa\u6765 - \u8fd9\u662f\u5224\u65ad\u6d3b\uff0c\u53ea\u8bb0\u65e5\u5fd7\u3002"))


def check_index_link_prefix(findings):
    """index.md 章节标题的路径，与其下 wikilink 的实际前缀是否一致。"""
    p = os.path.join(ROOT, "index.md")
    lines = io.open(p, encoding="utf-8").read().split("\n")
    cur, cur_line, bucket = None, 0, []

    def flush():
        if not cur or not bucket:
            return
        bad = {}
        for tgt in bucket:
            if "/" not in tgt:
                continue
            d = tgt.rsplit("/", 1)[0] + "/"
            if not d.startswith(cur):
                bad[d] = bad.get(d, 0) + 1
        if bad:
            findings.append(dict(
                cls=ASK, check="index-heading-link-mismatch", file="index.md", line=cur_line,
                what="章节标题的路径与其下 wikilink 的实际前缀不一致",
                claimed=cur,
                actual="; ".join("%s x%d" % (k, v) for k, v in sorted(bad.items())),
                note="标题和链接指向不同目录，说明笔记搬过家而标题没跟上。改哪一边取决于笔记应该在哪 - 要人判断。"))

    for i, line in enumerate(lines):
        m = re.match(r"^### `([^`]+)`", line)
        if m:
            flush()
            cur, cur_line, bucket = m.group(1).strip("/") + "/", i + 1, []
            continue
        if cur:
            for lm in re.finditer(r"\[\[([^\]|]+)", line):
                bucket.append(lm.group(1).strip())
    flush()


def check_claude_table(findings):
    """_CLAUDE.md 目录表 `| \\`_archive/x/\\` | N | ...` 的篇数（递归计）。"""
    p = os.path.join(ROOT, "_CLAUDE.md")
    lines = io.open(p, encoding="utf-8").read().split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\| `(_archive/[^`]+)` \| (\d+) \|", line)
        if not m:
            continue
        relpath, claimed = m.group(1).strip("/"), int(m.group(2))
        actual = md_files_recursive(relpath)
        if actual is None:
            findings.append(dict(
                cls=ASK, check="claude-table-path", file="_CLAUDE.md", line=i + 1,
                what="目录表里的目录不存在", claimed=relpath, actual="目录不存在",
                note="同 index-heading-path：先搞清笔记去哪了。"))
            continue
        if claimed != actual:
            old = "| `%s/` | %d |" % (relpath, claimed)
            findings.append(dict(
                cls=AUTOUPDATE, check="claude-table-count", file="_CLAUDE.md", line=i + 1,
                what="目录表篇数与实际不符（递归计）", claimed=claimed, actual=actual,
                fix_line=i, fix_old=line,
                fix_new=line.replace(old, "| `%s/` | %d |" % (relpath, actual), 1)))


def check_claude_table_breakdown(findings):
    """目录表行里的内联明细 `子目录/`(N) 是否还对得上。

    这个检查是 apply 之后发现的盲区：脚本只"拥有"数字那一列，
    把 `| _archive/03-大模型/ | 145 |` 改成 55 之后，
    同一行的明细仍写着 `AI_Agent/`(91)，整行反而更自相矛盾了。
    重写明细要决定"搬走的那批怎么说"，是判断活 -> log。
    """
    p = os.path.join(ROOT, "_CLAUDE.md")
    lines = io.open(p, encoding="utf-8").read().split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\| `(_archive/[^`]+)` \| (\d+) \|(.*)$", line)
        if not m:
            continue
        parent, total, rest = m.group(1).strip("/"), int(m.group(2)), m.group(3)
        parts = re.findall(r"`([^`]+?)/`\((\d+)\)", rest)
        root_m = re.search(r"\u6839\u76ee\u5f55\((\d+)\)", rest)
        if not parts:
            continue
        subtotal = sum(int(n) for _, n in parts) + (int(root_m.group(1)) if root_m else 0)

        gone = [sub for sub, _ in parts
                if not os.path.isdir(os.path.join(ROOT, parent, sub.strip("/")))]
        if gone:
            findings.append(dict(
                cls=ASK, check="claude-table-breakdown-path", file="_CLAUDE.md", line=i + 1,
                what="\u76ee\u5f55\u8868\u884c\u7684\u5185\u8054\u660e\u7ec6\u91cc\u6709\u5df2\u4e0d\u5b58\u5728\u7684\u5b50\u76ee\u5f55",
                claimed=parent + " \u660e\u7ec6: " + ", ".join(gone),
                actual="\u8fd9\u4e9b\u5b50\u76ee\u5f55\u5df2\u4e0d\u5728",
                note="\u7b14\u8bb0\u642c\u5230\u54ea\u4e86\u3001\u8be5\u600e\u4e48\u91cd\u5199\u8fd9\u6bb5\u660e\u7ec6\uff0c\u9700\u8981\u4eba\u5224\u65ad\u3002"))
        elif subtotal != total:
            findings.append(dict(
                cls=LOG, check="claude-table-breakdown-sum", file="_CLAUDE.md", line=i + 1,
                what="\u76ee\u5f55\u8868\u884c\u7684\u5185\u8054\u660e\u7ec6\u52a0\u8d77\u6765\u5bf9\u4e0d\u4e0a\u603b\u6570",
                claimed="\u603b\u6570 %d" % total, actual="\u660e\u7ec6\u5408\u8ba1 %d" % subtotal,
                note="\u811a\u672c\u53ea\u62e5\u6709\u6570\u5b57\u90a3\u4e00\u5217\uff0c\u4e0d\u6539\u6563\u6587\u660e\u7ec6\u3002"))


def check_claude_scale(findings):
    """_CLAUDE.md 的"规模"行：各区篇数与总数。"""
    p = os.path.join(ROOT, "_CLAUDE.md")
    s = io.open(p, encoding="utf-8").read()
    m = re.search(r"^- \*\*规模：\*\*.*$", s, re.M)
    if not m:
        findings.append(dict(cls=LOG, check="claude-scale-missing", file="_CLAUDE.md", line=0,
                             what="找不到'规模'行", claimed="", actual="", note="格式变了，脚本需要更新。"))
        return
    line = m.group(0)
    areas = ["_archive", "content/posts", "Projects", "Daily", "Ideas"]
    real = {a: md_files_recursive(a) or 0 for a in areas}
    total = sum(real.values())
    new = ("- **规模：** 约 %d 篇笔记（%s，%s 由 `scripts/vault_drift.py` 重算；不含根目录说明文件）"
           % (total,
              " + ".join("`%s/` %d" % (a, real[a]) for a in areas),
              date.today().isoformat()))
    if line.strip() != new.strip():
        findings.append(dict(
            cls=AUTOUPDATE, check="claude-scale", file="_CLAUDE.md", line=s[:m.start()].count("\n") + 1,
            what="规模行与实际不符", claimed=line.strip()[:90], actual="总计 %d 篇" % total,
            fix_old=line, fix_new=new))


def check_duplicate_basenames(findings):
    """重名 basename 清单（必须用完整路径链接的那些）。"""
    # Logs/ 与 Daily/ 的 YYYY-MM-DD.md 按约定本来就同名，不算重名问题，
    # 否则每写一天日记这个数字就跳一次（抽样核对时发现 2026-08-30 就是这么混进来的）。
    date_named = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    seen = {}
    for rel in all_notes():
        base = os.path.basename(rel)[:-3]
        top = rel.split(os.sep)[0]
        if top in ("Logs", "Daily") and date_named.match(base):
            continue
        seen.setdefault(base, []).append(rel)
    dups = {k: v for k, v in seen.items() if len(v) > 1}

    p = os.path.join(ROOT, "_CLAUDE.md")
    s = io.open(p, encoding="utf-8").read()
    m = re.search(r"\*\*剩余 (\d+) 个重名 basename\*\*", s)
    if m:
        claimed = int(m.group(1))
        if claimed != len(dups):
            findings.append(dict(
                cls=AUTOUPDATE, check="dup-basename-count", file="_CLAUDE.md",
                line=s[:m.start()].count("\n") + 1,
                what="重名 basename 数与实际不符", claimed=claimed, actual=len(dups),
                sample=sorted(dups),
                fix_old=m.group(0),
                fix_new="**剩余 %d 个重名 basename**" % len(dups)))
    else:
        findings.append(dict(cls=LOG, check="dup-basename-claim-missing", file="_CLAUDE.md", line=0,
                             what="找不到重名 basename 的声明", claimed="",
                             actual="实际 %d 个" % len(dups), note="格式变了。"))
    return dups


def check_root_claude(findings):
    """CLAUDE.md（每会话都加载的那份）里的可重算数字。

    _CLAUDE.md 是手册、CLAUDE.md 是硬约束，后者才是每个会话必读的。
    它里面的数字一样会陈旧，而陈旧的发布风险提示比没有提示更危险
    （2026-12-30 实测：它当时写"26/42 篇缺 draft 字段"，实际已是 0 篇，
    真正的风险是 105 篇 draft: false，提示反而把注意力引偏了）。
    """
    fp = os.path.join(ROOT, "CLAUDE.md")
    if not os.path.isfile(fp):
        return
    s = io.open(fp, encoding="utf-8").read()

    # (1) 全库笔记总数
    # "index.md（N 篇笔记的分组清单）"说的是**目录收录了多少条**，
    # 不是全库文件数 - all_notes() 还含 Logs/、Research/ 和根目录说明文件。
    # 与 index-heading-count 同一个判据：index.md 是 catalog，数的是条目。
    m = re.search(r"\uff08(\d+) \u7bc7\u7b14\u8bb0\u7684\u5206\u7ec4\u6e05\u5355", s)
    if m:
        actual = sum(1 for l in io.open(os.path.join(ROOT, "index.md"), encoding="utf-8")
                     if re.match(r"^\s*-\s*\[\[", l))
        if int(m.group(1)) != actual:
            findings.append(dict(
                cls=AUTOUPDATE, check="root-claude-total", file="CLAUDE.md",
                line=s[:m.start()].count("\n") + 1,
                what="\u5bfc\u822a\u76ee\u5f55\u884c\u7684\u7b14\u8bb0\u603b\u6570\u4e0e\u5b9e\u9645\u4e0d\u7b26",
                claimed=int(m.group(1)), actual=actual,
                fix_old=m.group(0),
                fix_new="\uff08%d \u7bc7\u7b14\u8bb0\u7684\u5206\u7ec4\u6e05\u5355" % actual))

    # (2) content/posts/ 的 draft 三元组
    m = re.search(r"`draft: true` (\d+) \u7bc7 / `draft: false` (\d+) \u7bc7 / \u7f3a\u5b57\u6bb5 (\d+) \u7bc7", s)
    if m:
        t = f = miss = 0
        for rel in all_notes():
            if not rel.startswith("content" + os.sep + "posts" + os.sep):
                continue
            fm = read_frontmatter(rel)
            if fm is None:
                miss += 1
                continue
            dm = re.search(r"^draft:\s*(\S+)\s*$", fm, re.M)
            if not dm:
                miss += 1
            elif dm.group(1) == "true":
                t += 1
            else:
                f += 1
        if (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (t, f, miss):
            findings.append(dict(
                cls=AUTOUPDATE, check="root-claude-draft-counts", file="CLAUDE.md",
                line=s[:m.start()].count("\n") + 1,
                what="CLAUDE.md \u91cc\u7684 draft \u72b6\u6001\u8ba1\u6570\u4e0e\u5b9e\u9645\u4e0d\u7b26",
                claimed="true %s / false %s / \u7f3a %s" % (m.group(1), m.group(2), m.group(3)),
                actual="true %d / false %d / \u7f3a %d" % (t, f, miss),
                fix_old=m.group(0),
                fix_new="`draft: true` %d \u7bc7 / `draft: false` %d \u7bc7 / \u7f3a\u5b57\u6bb5 %d \u7bc7" % (t, f, miss)))

    # (3) 重名 basename 数与涉及文件数
    m = re.search(r"\u5168\u5e93 (\d+) \u4e2a\u91cd\u540d basename\u3001\u6d89\u53ca (\d+) \u4e2a\u6587\u4ef6", s)
    if m:
        date_named = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        seen = {}
        for rel in all_notes():
            base = os.path.basename(rel)[:-3]
            if rel.split(os.sep)[0] in ("Logs", "Daily") and date_named.match(base):
                continue
            seen.setdefault(base, []).append(rel)
        dups = {k: v for k, v in seen.items() if len(v) > 1}
        nfiles = sum(len(v) for v in dups.values())
        if (int(m.group(1)), int(m.group(2))) != (len(dups), nfiles):
            findings.append(dict(
                cls=AUTOUPDATE, check="root-claude-dups", file="CLAUDE.md",
                line=s[:m.start()].count("\n") + 1,
                what="CLAUDE.md \u91cc\u7684\u91cd\u540d basename \u7edf\u8ba1\u4e0e\u5b9e\u9645\u4e0d\u7b26",
                claimed="%s \u4e2a / %s \u4e2a\u6587\u4ef6" % (m.group(1), m.group(2)),
                actual="%d \u4e2a / %d \u4e2a\u6587\u4ef6" % (len(dups), nfiles),
                sample=sorted(dups),
                fix_old=m.group(0),
                fix_new="\u5168\u5e93 %d \u4e2a\u91cd\u540d basename\u3001\u6d89\u53ca %d \u4e2a\u6587\u4ef6" % (len(dups), nfiles)))


def check_publish_intent(findings):
    """content/posts/** 的发布意图 - 永远是 ask，脚本绝不自己改 draft。"""
    missing, explicit_false = [], []
    for rel in all_notes():
        if not rel.startswith("content" + os.sep + "posts" + os.sep):
            continue
        fm = read_frontmatter(rel)
        if fm is None:
            missing.append(rel)
        elif re.search(r"^draft:\s*false\s*$", fm, re.M):
            explicit_false.append(rel)
        elif not re.search(r"^draft:\s*", fm, re.M):
            missing.append(rel)

    if missing:
        findings.append(dict(
            cls=ASK, check="publish-draft-missing", file="content/posts/", line=0,
            what="会被 Hugo 构建的文章缺 `draft:` 字段（Hugo 默认 draft=false，缺字段即发布）",
            claimed="应全部显式标注", actual="%d 篇缺字段" % len(missing),
            sample=missing[:8],
            note="**绝不自动补。** 补 draft:true 会悄悄改变发布意图，补 false 更是一次发布行为。只能人逐篇确认。"))
    if explicit_false:
        findings.append(dict(
            cls=ASK, check="publish-draft-false", file="content/posts/", line=0,
            what="显式 `draft: false` 的文章（推送 master 即公开）",
            claimed="", actual="%d 篇" % len(explicit_false), sample=explicit_false[:8],
            note="可能完全是有意的。只提示，不动。"))


def check_claude_last_updated(findings):
    p = os.path.join(ROOT, "_CLAUDE.md")
    s = io.open(p, encoding="utf-8").read()
    m = re.search(r"^- \*\*最后更新：\*\* (\d{4}-\d{2}-\d{2})\s*$", s, re.M)
    if not m:
        return
    today = date.today().isoformat()
    if m.group(1) != today:
        findings.append(dict(
            cls=AUTOUPDATE, check="claude-last-updated", file="_CLAUDE.md",
            line=s[:m.start()].count("\n") + 1,
            what="最后更新日期陈旧", claimed=m.group(1), actual=today,
            fix_old=m.group(0), fix_new="- **最后更新：** %s" % today,
            only_with_others=True))


def check_build_health(findings):
    """跑一次真实构建，并核对最近一次 Pages 部署结论。

    加这项的缘由很具体：2026-07-12 至 2026-12-30，Pages 部署连续四次 failure，
    整站构建被 content/ 下一个 .html 文件卡死，**五个月没人发现** -
    因为没有任何机制去核对它。这和 CLAUDE.md 里那三处过时四个月的数字是同一个病。

    与其余检查的分工：那些管"文档说的话对不对"，这项管"东西还能不能构建、
    有没有真的发布出去"。构建坏了脚本不会也不该自己修（可能是内容、配置或主题），
    所以一律归 ask。
    """
    if not os.path.isfile(os.path.join(ROOT, "hugo.toml")):
        return

    hugo = shutil.which("hugo")
    if not hugo:
        findings.append(dict(
            cls=LOG, check="build-hugo-missing", file="(build)", line=0,
            what="本机没有 hugo，无法验证构建", claimed="", actual="hugo not on PATH",
            note="CI 仍会构建。要本地验证：brew install hugo。"))
    else:
        # 构建到临时目录，绝不碰仓库的 public/
        tmp = tempfile.mkdtemp(prefix="vault_drift_hugo_")
        try:
            r = subprocess.run([hugo, "--destination", tmp],
                               cwd=ROOT, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                errs = [l for l in (r.stdout + r.stderr).split("\n")
                        if l.startswith("ERROR") or "access denied" in l]
                findings.append(dict(
                    cls=ASK, check="build-fails", file="(build)", line=0,
                    what="**Hugo 构建失败 - 整站不会部署**",
                    claimed="应能构建", actual="退出码 %d" % r.returncode,
                    sample=errs[:3],
                    note="构建坏了 content/posts/ 就发布不出去，而且 CI 会一直红。"
                         "成因可能在内容、hugo.toml 或主题，脚本不猜也不自己改。"))
            else:
                m = re.search(r"Pages\s*\|\s*(\d+)", r.stdout)
                if m and int(m.group(1)) == 0:
                    findings.append(dict(
                        cls=ASK, check="build-empty", file="(build)", line=0,
                        what="构建成功但产出 0 页",
                        claimed="应有产出", actual="Pages 0",
                        note="常见原因是 themes/ 这个 submodule 没检出 - "
                             "git worktree 里测构建就会这样（2026-12-30 踩过）。"))
        except subprocess.TimeoutExpired:
            findings.append(dict(
                cls=LOG, check="build-timeout", file="(build)", line=0,
                what="构建超时（>300s）", claimed="", actual="timeout", note=""))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # --- 最近一次 Pages 部署的结论（需要 gh 且联网；拿不到就降级为 log）
    gh = shutil.which("gh")
    if not gh:
        return
    try:
        r = subprocess.run(
            [gh, "run", "list", "--limit", "1", "--json",
             "conclusion,status,headSha,createdAt"],
            cwd=ROOT, capture_output=True, text=True, timeout=30)
        if r.returncode != 0 or not r.stdout.strip():
            return
        runs = json.loads(r.stdout)
    except Exception:
        return
    if not runs:
        return

    run = runs[0]
    concl = run.get("conclusion") or run.get("status") or "unknown"
    sha = (run.get("headSha") or "")[:7]
    when = (run.get("createdAt") or "")[:10]

    if concl == "failure":
        findings.append(dict(
            cls=ASK, check="deploy-failing", file="(deploy)", line=0,
            what="**最近一次 Pages 部署失败 - 线上站点可能是旧的**",
            claimed="应为 success", actual="%s @ %s (%s)" % (concl, sha, when),
            note="跑 `gh run view --log-failed` 看原因。部署一直红就等于没在发布，"
                 "而这件事本身不会有人通知你。"))

    # 本地有未推送的提交时，提醒线上还不是当前状态
    try:
        r = subprocess.run(["git", "rev-list", "--count", "@{u}..HEAD"],
                           cwd=ROOT, capture_output=True, text=True, timeout=15)
        ahead = int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else 0
    except Exception:
        ahead = 0
    if ahead:
        findings.append(dict(
            cls=LOG, check="deploy-behind-local", file="(deploy)", line=0,
            what="本地有未推送的提交，线上不是当前状态",
            claimed="", actual="领先远端 %d 个提交；远端最近一次部署 %s @ %s" % (ahead, concl, sha),
            note="本库硬约束是绝不 git push，推送由库主自己决定。"))


def check_uncommitted(findings):
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return
    counts = {}
    for ln in out.split("\n"):
        if ln.strip():
            counts[ln[:2].strip() or "?"] = counts.get(ln[:2].strip() or "?", 0) + 1
    if counts.get("D", 0) > 20 or counts.get("??", 0) > 20:
        findings.append(dict(
            cls=LOG, check="bulk-uncommitted", file="(git)", line=0,
            what="工作区有大批未提交的增删",
            claimed="", actual="; ".join("%s=%d" % kv for kv in sorted(counts.items())),
            note="库主会在 Obsidian 里直接改并由 obsidian-git 自动提交，与 Claude 会话并行。成因需人确认，绝不'清理'。"))


# ------------------------------------------------------------------- 运行

def collect():
    findings = []
    check_index_headings(findings)
    check_index_link_prefix(findings)
    check_claude_table(findings)
    check_claude_table_breakdown(findings)
    check_claude_scale(findings)
    check_duplicate_basenames(findings)
    check_publish_intent(findings)
    check_root_claude(findings)
    check_claude_last_updated(findings)
    check_uncommitted(findings)
    check_build_health(findings)
    return findings


def apply_fixes(findings):
    """只改 autoupdate 类。按文件分组，用唯一字符串替换。"""
    real = [f for f in findings
            if f["cls"] == AUTOUPDATE and f.get("fix_old") and not f.get("only_with_others")]
    if not real:
        return 0, []
    by_file = {}
    for f in findings:
        if f["cls"] != AUTOUPDATE or not f.get("fix_old"):
            continue
        by_file.setdefault(f["file"], []).append(f)

    applied = []
    for fname, items in by_file.items():
        p = os.path.join(ROOT, fname)
        s = io.open(p, encoding="utf-8").read()
        for f in items:
            old, new = f["fix_old"], f["fix_new"]
            if old == new:
                continue
            if s.count(old) != 1:
                f["skipped"] = "锚点在文件中出现 %d 次，不唯一，跳过" % s.count(old)
                continue
            s = s.replace(old, new, 1)
            applied.append(f)
        io.open(p, "w", encoding="utf-8").write(s)
    return len(applied), applied


def fmt(findings, show_all=True):
    order = {AUTOUPDATE: 0, ASK: 1, LOG: 2}
    title = {AUTOUPDATE: "自主更新（已/可由脚本修复，无需询问）",
             ASK: "必须询问（涉及发布/删除/改写，脚本绝不自己动）",
             LOG: "仅记日志（无法自动判定，等累积）"}
    out = []
    for cls in (AUTOUPDATE, ASK, LOG):
        sub = [f for f in findings if f["cls"] == cls]
        out.append("\n## [%s] %s - %d 项" % (cls, title[cls], len(sub)))
        if not sub:
            out.append("   (无)")
        for f in sorted(sub, key=lambda x: (order[x["cls"]], x["file"], x["line"])):
            loc = "%s:%s" % (f["file"], f["line"]) if f["line"] else f["file"]
            out.append("   - %-34s %s" % (f["check"], loc))
            out.append("     %s" % f["what"])
            if f.get("claimed") != "" or f.get("actual") != "":
                out.append("     文档说: %s   |   实际: %s" % (f.get("claimed"), f.get("actual")))
            if f.get("sample"):
                out.append("     例: %s%s" % (", ".join(f["sample"][:4]),
                                              " ..." if len(f["sample"]) > 4 else ""))
            if f.get("note"):
                out.append("     > %s" % f["note"])
            if f.get("skipped"):
                out.append("     !! 未应用: %s" % f["skipped"])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not (a.check or a.apply):
        a.check = True

    findings = collect()

    if a.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2, default=str))
        return 1 if any(f["cls"] == AUTOUPDATE for f in findings) else 0

    print("vault_drift - 文档陈述 vs 仓库现状   (%s)" % date.today().isoformat())
    print("=" * 72)
    print(fmt(findings))

    if not a.apply:
        n = sum(1 for f in findings if f["cls"] == AUTOUPDATE)
        print("\n" + "=" * 72)
        print("检查完毕。%d 项可自主更新 -> `python3 scripts/vault_drift.py --apply`" % n)
        return 1 if n else 0

    # ---- 应用
    n, applied = apply_fixes(findings)
    print("\n" + "=" * 72)
    print("已应用 %d 项自主更新：" % n)
    for f in applied:
        print("   %s  %s:%s  %s -> %s" % (f["check"], f["file"], f["line"],
                                          f.get("claimed"), f.get("actual")))

    # ---- 自验证：重跑，断言 autoupdate 归零
    print("\n--- 自验证：重新从仓库现状重算 ---")
    again = collect()
    left = [f for f in again if f["cls"] == AUTOUPDATE]
    if left:
        print("FAIL - 仍有 %d 项 autoupdate 未收敛：" % len(left))
        for f in left:
            print("   %s %s:%s  文档说 %s / 实际 %s"
                  % (f["check"], f["file"], f["line"], f.get("claimed"), f.get("actual")))
        return 2
    print("PASS - autoupdate 类已归零（%d 项 ask / %d 项 log 按规则保留，需人处理）"
          % (sum(1 for f in again if f["cls"] == ASK),
             sum(1 for f in again if f["cls"] == LOG)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
