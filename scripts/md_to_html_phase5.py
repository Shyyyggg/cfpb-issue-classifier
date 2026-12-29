# -*- coding: utf-8 -*-
"""把阶段 5 报告 Markdown 转成 HTML（宋体、五号、单倍行距、2cm 页边距）。

用法：
    python -m scripts.md_to_html_phase5 report_phase5_final.md report_phase5.html
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 2.0cm 2.0cm 2.0cm 2.0cm; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: "SimSun", "宋体", "Songti SC", serif;
  font-size: 10.5pt; line-height: 1.32; color: #000;
}
h1 { font-size: 15pt; margin-bottom: 4pt; line-height: 1.3; text-align: center; font-family: "SimHei", "黑体", "SimSun", sans-serif; }
h2 { font-size: 12pt; margin: 7pt 0 2pt; border-bottom: 0.8pt solid #666; padding-bottom: 1.5pt;
     page-break-after: avoid; font-family: "SimHei", "黑体", "SimSun", sans-serif; }
h3 { font-size: 10.5pt; margin: 5pt 0 2pt; page-break-after: avoid; font-family: "SimHei", "黑体", "SimSun", sans-serif; }
p { margin: 1.2pt 0; text-align: left; page-break-inside: avoid; }
ul, ol { margin: 2pt 0 2pt 20pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 2.5pt 0 3pt; font-size: 10pt;
        page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 0.6pt solid #777; padding: 0.8pt 3pt; text-align: left; vertical-align: top; line-height: 1.25; }
th { background: #f0f0f0; font-weight: bold; }
.meta td { border: 0.6pt solid #999; }
.meta td:first-child { background: #f6f6f6; width: 16%; font-weight: bold; }
code, .mono { font-family: "Consolas", "Courier New", monospace; font-size: 9pt; background: #f4f4f4; padding: 0 1.5pt; }
pre { font-family: "Consolas", monospace; font-size: 9pt; background: #f7f7f7; border: 0.6pt solid #ccc; padding: 3pt 5pt; margin: 3pt 0; line-height: 1.3; white-space: pre-wrap; }
pre code { background: none; font-size: 9pt; padding: 0; }
.nw, .nb { white-space: nowrap; }
.pb { page-break-before: always; height: 0; margin: 0; }
.fig { text-align: center; margin: 3pt 0; page-break-inside: avoid; }
.fig img { max-width: 100%; }
.figcap { font-size: 10pt; color: #333; margin-top: 3pt; text-align: center; }
.cap { font-size: 10pt; color: #000; text-align: left; margin-top: 4pt; page-break-after: avoid; font-weight: bold; }
.small { font-size: 10pt; color: #333; }
p.note { font-size: 9.5pt; color: #222; margin: -1pt 0 4pt; }
.abstract { border: 0.8pt solid #555; padding: 6pt 8pt; margin: 6pt 0; background: #fafafa; }
a { color: #1a4fa0; text-decoration: none; }
"""

META = [
    ("项目阶段", "阶段 5：创新、部署与最终综合（A3 + Platt 置信度校准）"),
    ("日期", "2026-12-29"),
    ("团队成员", "邵飞翔、沈勇"),
    ("仓库地址", '<a href="https://github.com/Shyyyggg/cfpb-issue-classifier">'
                 "https://github.com/Shyyyggg/cfpb-issue-classifier</a>"),
    ("提交版本", '基线模型 <code>fusion_no_h_lr-v1.joblib</code>（sha256 <code>7a9dd9c326aebdb8049a0cbb3acfb37bad856120b40dea3d2ddd1e5e925ed86b</code>，'
                 '模型训练 commit <code>1c9a16e</code>）冻结不变；阶段 5 新增校准层与评估，'
                 '策略文件 <code>models/phase5/calibration_policy.json</code>；报告提交标签 <code>phase-5-submission</code>'),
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

    title = ""
    body_start = 1
    for i, ln in enumerate(lines):
        if ln.startswith("# "):
            title = ln[2:].strip()
            body_start = i + 1
            break
    rest = lines[body_start:]
    while rest and not rest[0].strip():
        rest.pop(0)
    if rest and rest[0].startswith("|"):
        while rest and rest[0].startswith("|"):
            rest.pop(0)
    body_md = "\n".join(rest)

    html_body = markdown.markdown(body_md, extensions=["tables", "fenced_code", "sane_lists"])
    html_body = re.sub(r"<p>\[\[break\]\]</p>", '<div class="pb"></div>', html_body)
    html_body = re.sub(r"<p><img ([^>]*?)></p>", r'<div class="fig"><img \1></div>', html_body)
    html_body = re.sub(r'(</div>)\s*<p>(图\s*\d[^<]*)</p>', r'\1\n<div class="figcap">\2</div>', html_body)
    html_body = re.sub(r"<p><strong>(表\s*\d[^<]*)</strong></p>", r'<div class="cap">\1</div>', html_body)
    html_body = re.sub(r"<p>(注：)", r'<p class="note">\1', html_body)

    def nowrap(m):
        tag, attrs, inner = m.group(1), m.group(2), m.group(3)
        text = re.sub(r"<[^>]+>", "", inner).strip()
        if text and len(text.replace(" ", "")) <= 6:
            return '<%s%s class="nw">%s</%s>' % (tag, attrs, inner, tag)
        return m.group(0)

    html_body = re.sub(r"<(td|th)([^>]*)>(.*?)</\1>", nowrap, html_body)
    # 摘要段加边框
    html_body = re.sub(r"<p><strong>摘要。", '<div class="abstract"><strong>摘要。', html_body, count=1)
    if '<div class="abstract">' in html_body:
        html_body = html_body.replace("</p>", "</div>", 1)
    html_body = embed_images(html_body, md_path.parent)

    first = META[0]
    second = META[1]
    meta_rows = (
        '  <tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>\n' % (first[0], first[1], second[0], second[1])
    ) + "\n".join('  <tr><td>%s</td><td colspan="3">%s</td></tr>' % (k, v) for k, v in META[2:])

    doc = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>shaofeixiang_shenyong_phase5_report</title>
<style>%s</style>
</head>
<body>

<h1>%s</h1>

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
