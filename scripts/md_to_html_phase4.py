# -*- coding: utf-8 -*-
"""把阶段 4 报告 Markdown 转成与阶段 1／2 同一套版式的 HTML。

为什么单独写：阶段 1、2 的 PDF 是「HTML → Chrome 无头打印」出的，
版式（微软雅黑 10.5pt、页边距 2cm、行距 1.5、标题带下划线）与阶段 4 之前
走的 Word 管线完全不同。要“排版和阶段一阶段二一样”，就得回到同一条管线。

用法：
    python -m scripts.md_to_html_phase3 report_phase4_final.md out.html
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 1.25cm 1.45cm; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif;
  font-size: 10pt; line-height: 1.25; color: #1a1a1a;
}
h1 { font-size: 15pt; margin-bottom: 3pt; line-height: 1.3; }
h2 { font-size: 12pt; margin: 5pt 0 1.5pt; border-bottom: 1px solid #999; padding-bottom: 2pt;
     page-break-after: avoid; }
h3 { font-size: 10.5pt; margin: 4pt 0 1.5pt; page-break-after: avoid; }
p { margin: 1.0pt 0; text-align: justify; page-break-inside: avoid; }
ul, ol { margin: 2pt 0 2pt 20pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0; font-size: 9pt;
        page-break-inside: avoid; }
tr { page-break-inside: avoid; }
table.brk { page-break-before: always; }
th, td { border: 0.6pt solid #888; padding: 0.6pt 3.5pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; font-weight: bold; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.meta td { border: 0.6pt solid #999; }
.meta td:first-child { background: #f6f6f6; width: 20%; font-weight: bold; }
code, .mono { font-family: "Consolas", "Courier New", monospace; font-size: 8.6pt; background: #f4f4f4; padding: 0 2pt; }
pre { font-family: "Consolas", monospace; font-size: 8.5pt; background: #f7f7f7; border: 0.6pt solid #ccc; padding: 4pt 6pt; margin: 3pt 0; line-height: 1.28; white-space: pre-wrap; }
pre code { background: none; font-size: 8.5pt; padding: 0; }
.nw, .nb { white-space: nowrap; }
.pb { page-break-before: always; height: 0; margin: 0; }
.fig { text-align: center; margin: 3pt 0; page-break-inside: avoid; }
.fig img { max-width: 60%; }
.figcap { font-size: 9pt; color: #444; margin-top: 3pt; text-align: center; }
.cap { font-size: 9pt; color: #444; text-align: center; margin-top: 1pt; page-break-after: avoid; }
.small { font-size: 8.8pt; color: #333; }
p.note { font-size: 9pt; color: #333; margin: -2pt 0 4pt; }
.abstract { border: 0.8pt solid #666; padding: 7pt 10pt; margin: 8pt 0; background: #fafafa; }
a { color: #1a4fa0; text-decoration: none; }
"""

META = [
    ("项目阶段", "阶段 4：集成系统与评估（A3 最终版）"),
    ("日期", "2026-12-20"),
    ("团队成员", "邵飞翔、沈勇"),
    ("仓库地址", '<a href="https://github.com/Shyyyggg/cfpb-issue-classifier">'
                 "https://github.com/Shyyyggg/cfpb-issue-classifier</a>"),
    ("提交版本", 'A3 修订；模型训练 commit <code>1c9a16e</code>；报告提交标签 <code>phase-4-submission</code>（最终版）；'
                 '唯一部署产物为 <code>fusion_no_h_lr-v1.joblib</code>，'
                 'sha256 <code>7a9dd9c326aebdb8049a0cbb3acfb37bad856120b40dea3d2ddd1e5e925ed86b</code>'),
]


def embed_images(html: str, base: Path) -> str:
    def rep(m: re.Match) -> str:
        src = m.group(1)
        p = base / src
        if not p.exists():
            return m.group(0)
        data = base64.b64encode(p.read_bytes()).decode()
        return 'src="data:image/png;base64,%s"' % data

    return re.sub(r'src="([^"]+\.png)"', rep, html)


def build(md_path: Path, out_path: Path) -> None:
    raw = md_path.read_text(encoding="utf-8")
    lines = raw.split("\n")

    # 标题：第一行 # …
    title = ""
    body_start = 1
    for i, ln in enumerate(lines):
        if ln.startswith("# "):
            title = ln[2:].strip()
            body_start = i + 1
            break
    # 跳过原 meta 表（首个 |…| 块）
    rest = lines[body_start:]
    while rest and not rest[0].strip():
        rest.pop(0)
    if rest and rest[0].startswith("|"):
        while rest and rest[0].startswith("|"):
            rest.pop(0)
    body_md = "\n".join(rest)

    html_body = markdown.markdown(body_md, extensions=["tables", "fenced_code", "sane_lists"])

    # 手工断页：markdown 里写一行 [[break]]，渲染成强制换页的空块（避免标题落在页底成孤行）
    html_body = re.sub(r"<p>\[\[break\]\]</p>", '<div class="pb"></div>', html_body)

    # 图片：<p><img …></p> → .fig 容器
    html_body = re.sub(r"<p><img ([^>]*?)></p>", r'<div class="fig"><img \1></div>', html_body)
    # 图注：紧跟 .fig 的 <p>图 N…</p>
    html_body = re.sub(r'(</div>)\s*<p>(图\s*\d[^<]*)</p>', r'\1\n<div class="figcap">\2</div>', html_body)
    # 表题：<p><strong>表 N …</strong></p> → .cap
    html_body = re.sub(r"<p><strong>(表\s*\d[^<]*)</strong></p>", r'<div class="cap">\1</div>', html_body)
    # 表注：以“注：”开头的段落排成小字
    html_body = re.sub(r"<p>(注：)", r'<p class="note">\1', html_body)
    # 短单元格不换行（“有叙事”“排名”“16,931”这类被挤成两行很难看；"1 正常成功" 这种
    # 带空格的短标签也会被窄列逐字竖排，所以按去掉空格后的字数判断）
    def nowrap(m):
        tag, attrs, inner = m.group(1), m.group(2), m.group(3)
        text = re.sub(r"<[^>]+>", "", inner).strip()
        if text and len(text.replace(" ", "")) <= 6:
            return '<%s%s class="nw">%s</%s>' % (tag, attrs, inner, tag)
        return m.group(0)

    html_body = re.sub(r"<(td|th)([^>]*)>(.*?)</\1>", nowrap, html_body)

    html_body = embed_images(html_body, md_path.parent)

    meta_rows = "\n".join(
        "  <tr><td>%s</td><td colspan=\"3\">%s</td></tr>" % (k, v) for k, v in META
    )
    # 前两行（项目阶段＋日期）按阶段 2 的四列布局
    first = META[0]
    second = META[1]
    meta_rows = (
        '  <tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>\n' % (first[0], first[1], second[0], second[1])
    ) + "\n".join("  <tr><td>%s</td><td colspan=\"3\">%s</td></tr>" % (k, v) for k, v in META[2:])

    doc = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>shaofeixiang_shenyong_phase4_report</title>
<style>%s</style>
</head>
<body>

<h1>%s</h1>
<p class="small">CFPB Consumer Complaint Issue Classification: Integrated System and Evaluation</p>

<table class="meta">
%s
</table>

%s

</body>
</html>
""" % (CSS, title, meta_rows, html_body)

    out_path.write_text(doc, encoding="utf-8")
    print("saved", out_path, "chars", len(doc))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
