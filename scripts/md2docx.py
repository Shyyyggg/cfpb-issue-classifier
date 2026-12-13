# -*- coding: utf-8 -*-
"""把报告 Markdown 转成排版好的 DOCX（供 Word 导出 PDF）。

只处理本项目报告用到的子集：# / ## / ### 标题、段落、**粗体**、`代码`、
无序与有序列表、GFM 表格、``` 代码块、图片占位。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CJK_FONT = "宋体"
CJK_HEAD = "黑体"
LATIN_FONT = "Times New Roman"


def set_run_font(run, size: float, bold: bool = False, cjk: str = CJK_FONT):
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = LATIN_FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), LATIN_FONT)
    rfonts.set(qn("w:hAnsi"), LATIN_FONT)
    rfonts.set(qn("w:eastAsia"), cjk)


def add_rich_text(par, text: str, size: float, base_bold: bool = False):
    """处理 **粗体** 与 `代码`，其余原样。"""
    tokens = re.split(r"(\*\*.+?\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = par.add_run(tok[2:-2])
            set_run_font(r, size, bold=True)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = par.add_run(tok[1:-1])
            set_run_font(r, size - 0.5, bold=base_bold)
            r.font.name = "Consolas"
        else:
            r = par.add_run(tok)
            set_run_font(r, size, bold=base_bold)


def shade(cell, hex_color: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcpr.append(shd)


def set_cell_margins(table, top=40, bottom=40, left=70, right=70):
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tblpr.append(mar)


def set_col_widths(table, rows, total_cm: float):
    """按各列最长文本长度分配列宽，避免 CI 之类被折成两行。"""
    ncol = len(rows[0])
    maxlen = []
    for j in range(ncol):
        m = 0
        for r in rows:
            if j < len(r):
                # 中日韩字符按 2 个宽度计
                w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in str(r[j]))
                m = max(m, w)
        maxlen.append(m)
    weights = [max(6, min(30, m)) for m in maxlen]
    total = sum(weights)
    for j, w in enumerate(weights):
        width = Cm(total_cm * w / total)
        for cell in table.columns[j].cells:
            cell.width = width


def add_table(doc, rows, size, total_cm: float = 17.0):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_cell_margins(table)
    for j, txt in enumerate(header):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        add_rich_text(p, txt, size - 0.5, base_bold=True)
        shade(cell, "EDEDED")
    for i, row in enumerate(body, start=1):
        for j in range(len(header)):
            txt = row[j] if j < len(row) else ""
            cell = table.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            add_rich_text(p, txt, size - 0.5)
    set_col_widths(table, rows, total_cm)

    # 表头跨页重复 + 单行不跨页断开：长表被分页时，续页仍有表头
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(th)
    for r in table.rows:
        r._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    return table


def parse_md(text: str):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            yield ("code", "\n".join(buf))
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            yield ("h", (len(m.group(1)), m.group(2).strip()))
            i += 1
            continue

        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                yield ("table", rows)
            continue

        if re.match(r"^!\[.*?\]\(.*?\)$", stripped):
            yield ("img", stripped)
            i += 1
            continue

        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            ordered = bool(re.match(r"^\d+\.\s+", stripped))
            buf = []
            while i < len(lines):
                cur = lines[i].strip()
                mo = re.match(r"^(\d+)\.\s+(.*)$", cur)
                mu = re.match(r"^[-*]\s+(.*)$", cur)
                if not (mo or mu):
                    break
                buf.append((mo.group(1), mo.group(2)) if mo else (None, mu.group(1)))
                i += 1
            yield ("olist" if ordered else "list", buf)
            continue

        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", "```"))
                    or re.match(r"^([-*]|\d+\.)\s+", nxt)
                    or re.match(r"^!\[.*?\]\(.*?\)$", nxt)):
                break
            buf.append(nxt)
            i += 1
        yield ("p", " ".join(buf))


def build(md_path: Path, out_path: Path, body_pt=10.0, lh=1.30,
          margin_cm=2.2, table_pt=7.9):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(margin_cm)
    sec.left_margin = sec.right_margin = Cm(margin_cm)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN_FONT
    normal.font.size = Pt(body_pt)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)

    text = md_path.read_text(encoding="utf-8")

    for kind, payload in parse_md(text):
        if kind == "h":
            level, title = payload
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(10)
                r = p.add_run(title)
                set_run_font(r, body_pt + 6, bold=True, cjk=CJK_HEAD)
            else:
                sizes = {2: body_pt + 3, 3: body_pt + 1.5, 4: body_pt + 0.5}
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(8 if level == 2 else 5)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(title)
                set_run_font(r, sizes.get(level, body_pt), bold=True, cjk=CJK_HEAD)
        elif kind == "p":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(2.2)
            pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
            pf.line_spacing = lh
            pf.first_line_indent = Cm(0.0)
            add_rich_text(p, payload, body_pt)
        elif kind == "list":
            for _, item in payload:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_before = Pt(0)
                pf.space_after = Pt(2)
                pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                pf.line_spacing = lh
                pf.left_indent = Cm(0.6)
                pf.first_line_indent = Cm(-0.3)
                add_rich_text(p, "· " + item, body_pt)
        elif kind == "olist":
            for num, item in payload:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_before = Pt(0)
                pf.space_after = Pt(2)
                pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                pf.line_spacing = lh
                pf.left_indent = Cm(0.7)
                pf.first_line_indent = Cm(-0.7)
                add_rich_text(p, f"{num}. " + item, body_pt)
        elif kind == "table":
            add_table(doc, payload, table_pt, total_cm=21.0 - 2 * margin_cm)
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(0)
            spacer.paragraph_format.line_spacing = Pt(4)
        elif kind == "code":
            for ln in payload.splitlines():
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)
                pf.line_spacing = 1.0
                pf.left_indent = Cm(0.5)
                r = p.add_run(ln if ln else " ")
                set_run_font(r, body_pt - 1.5)
                r.font.name = "Consolas"
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "img":
            m = re.search(r"!\[.*?\]\((?P<src>[^)]+)\)", payload)
            src = Path(m.group("src")) if m else None
            cand = None
            if src is not None:
                for base in (md_path.parent, Path.cwd()):
                    p2 = (base / src)
                    if p2.exists():
                        cand = p2
                        break
            if cand is not None:
                # 单栏图（混淆条形图）8.7 cm、双面板图 1 10.4 cm：
                # 这是 8 页版面上限，再宽会把 §12.3 挤到第 9 页。
                w = Cm(8.7) if "fig2" in str(cand) else Cm(10.4)
                doc.add_picture(str(cand), width=w)
                picpar = doc.paragraphs[-1]
                picpar.alignment = WD_ALIGN_PARAGRAPH.CENTER
                picpar.paragraph_format.keep_with_next = True
                picpar.paragraph_format.space_before = Pt(4)
                picpar.paragraph_format.space_after = Pt(2)
            else:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(f"［图缺失：{src}］")
                set_run_font(r, body_pt - 1)
                r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    md = Path(sys.argv[1])
    out = Path(sys.argv[2])
    body = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    lh = float(sys.argv[4]) if len(sys.argv) > 4 else 1.30
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 2.2
    build(md, out, body_pt=body, lh=lh, margin_cm=margin)
    print(f"saved {out}")
