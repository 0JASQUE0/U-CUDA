"""report.md -> report.docx: md_to_docx.py из скилла u-1152-writer-rus (ГОСТ 14 пт / 1.5)
плюс картинки и таблицы.
  Строка  [[IMG:file.png|Рисунок N — подпись]]   -> картинка по ширине текста и подпись
  Блок    | a | b |  (строки таблицы Markdown, разделитель |---| пропускается) -> таблица Word
Ячейки таблиц могут содержать $LaTeX$."""
import sys, os, re, glob
SK = glob.glob(os.path.expandvars(
    r"%LOCALAPPDATA%\Claude-Data\*\rpm\*\*\*\skills\u-1152-writer-rus\scripts\md_to_docx.py"))[0]
sys.path.insert(0, os.path.dirname(SK))
import md_to_docx as M
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

here = os.path.dirname(os.path.abspath(__file__))
src, dst = os.path.join(here, "report.md"), os.path.join(here, "report.docx")
lines = open(src, encoding="utf-8").read().splitlines()

# Таблицы и картинки заменяются маркерами-абзацами; после сборки маркеры подменяются.
blocks, out, i = {}, [], 0
while i < len(lines):
    s = lines[i].strip()
    if s.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            r = lines[i].strip().strip("|")
            if not re.match(r"^\s*:?-+", r):
                rows.append([c.strip() for c in r.split("|")])
            i += 1
        key = f"TABMARK{len(blocks)}"
        blocks[key] = ("tab", rows)
        out += ["", key, ""]
        continue
    m = re.match(r"^\[\[IMG:([^|]+)\|(.*)\]\]$", s)
    if m:
        key = f"IMGMARK{len(blocks)}"
        blocks[key] = ("img", m.group(1), m.group(2))
        out += ["", key, ""]
    else:
        out.append(lines[i])
    i += 1
tmp = os.path.join(here, "_tmp.md")
open(tmp, "w", encoding="utf-8").write("\n".join(out))


class A: pass
a = A(); a.size = 14; a.spacing = 1.5; a.indent = 1.25; a.margin = 2.5; a.font = "Times New Roman"
M.build(tmp, dst, a)
os.remove(tmp)

doc = Document(dst)
width = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
for p in list(doc.paragraphs):
    key = p.text.strip()
    if key not in blocks:
        continue
    b = blocks[key]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if b[0] == "img":
        p.add_run().add_picture(os.path.join(here, b[1]), width=width)
        # подпись — следующий абзац
        new = p.insert_paragraph_before("")  # временно перед, потом переставим
        p._p.addnext(new._p)
        M.fill(new, b[2])
        new.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        new.paragraph_format.first_line_indent = Cm(0)
        for r in new.runs: r.font.size = Pt(12)
    else:
        rows = b[1]
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        for ri, row in enumerate(rows):
            for ci, txt in enumerate(row):
                cell = t.cell(ri, ci)
                cp = cell.paragraphs[0]
                cp.paragraph_format.first_line_indent = Cm(0)
                cp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.line_spacing = 1.0
                M.fill(cp, txt)
                for r in cp.runs:
                    r.font.size = Pt(12)
                    if ri == 0: r.bold = True
        p._p.addnext(t._tbl)
        p._p.getparent().remove(p._p)
doc.save(dst)
print("saved", dst)
