import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import nsdecls
from docx.oxml import parse_xml

IN = Path(r'E:\南宁市街区尺度绿色悖论\manuscript_complete.md')
OUT = Path(r'E:\南宁市街区尺度绿色悖论\manuscript_complete.docx')

def setup_styles(doc):
    s = doc.styles["Normal"]
    s.font.name = "Times New Roman"
    s.font.size = Pt(12)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    s.paragraph_format.space_after = Pt(6)
    for lvl, sz in [(1, 14), (2, 12), (3, 12)]:
        hn = f"Heading {lvl}"
        if hn in doc.styles:
            h = doc.styles[hn]
            h.font.name = "Times New Roman"
            h.font.size = Pt(sz)
            h.font.bold = True
            h.font.color.rgb = RGBColor(0, 0, 0)
            if lvl == 3:
                h.font.italic = True
            h.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run()
    r1._r.append(parse_xml(f"<w:fldChar {nsdecls('w')} w:fldCharType='begin'/>"))
    r2 = fp.add_run()
    r2._r.append(parse_xml(f"<w:instrText {nsdecls('w')} xml:space='preserve'> PAGE </w:instrText>"))
    r3 = fp.add_run()
    r3._r.append(parse_xml(f"<w:fldChar {nsdecls('w')} w:fldCharType='end'/>"))

def addp(doc, text, style="Normal"):
    p = doc.add_paragraph(style=style)
    parts = re.split(r"(\*\*.*?\*\*|\*.*?\*)", text)
    for part in parts:
        if not part: continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and part.endswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            p.add_run(part)
    return p

def maketbl(doc, rows):
    if not rows: return
    n = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, rd in enumerate(rows):
        for j, ct in enumerate(rd):
            c = t.cell(i, j); c.text = ""
            rn = c.paragraphs[0].add_run(ct)
            rn.font.name = "Times New Roman"; rn.font.size = Pt(10)
            if i == 0:
                rn.bold = True
                sh = parse_xml(f"<w:shd {nsdecls('w')} w:fill='F2F2F2' w:val='clear'/>")
                c._tc.get_or_add_tcPr().append(sh)

txt = IN.read_text(encoding="utf-8")
lines = txt.split("\n")
doc = Document()
setup_styles(doc)
i = 0
title_set = False

while i < len(lines):
    s = lines[i].strip()
    if not s: i += 1; continue
    if s.startswith("'''"): i += 1; continue

    if s.startswith("# ") and not title_set and "Target" not in s and "Writing" not in s:
        title_set = True
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(s[2:])
        r.font.name = "Times New Roman"; r.font.size = Pt(16); r.bold = True
        i += 1; continue

    if s.startswith("## "):
        addp(doc, s[3:], style="Heading 2")
        i += 1; continue

    if s.startswith("### "):
        addp(doc, s[4:], style="Heading 3")
        i += 1; continue

    if s.startswith("|") and s.endswith("|"):
        rows = []
        while i < len(lines):
            cl = lines[i].strip()
            if cl.startswith("|") and cl.endswith("|"):
                if not re.match(r"^[\s|:-]+$", cl):
                    cells = [c.strip() for c in cl.split("|")[1:-1]]
                    rows.append(cells)
                i += 1
            else: break
        if rows: maketbl(doc, rows)
        continue

    if s in ("---", "***", "___"):
        i += 1; continue

    addp(doc, s)
    i += 1

doc.save(str(OUT))
print("DOCX saved:", OUT)

