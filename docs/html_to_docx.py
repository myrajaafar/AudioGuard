"""html_to_docx.py - converts docs/report.html into a Word document.

Run:  python html_to_docx.py
Out:  docs/project3.docx  (copied to ..\\project3.docx by the caller if wanted)
"""

import base64
import os
import re
import tempfile

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE, "report.html")
OUT_PATH = os.path.join(BASE, "project3.docx")

GREEN = RGBColor(0x17, 0x7A, 0x44)
RED = RGBColor(0xB0, 0x30, 0x30)

soup = BeautifulSoup(open(HTML_PATH, encoding="utf-8").read(), "html.parser")
doc = Document()

# --- page + base style (mirror the PDF: A4, 15 mm margins, Georgia 10 pt) --
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = Cm(1.5)
sec.left_margin = sec.right_margin = Cm(1.5)

normal = doc.styles["Normal"]
normal.font.name = "Georgia"
normal.font.size = Pt(10)
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(4)


def add_runs(par: paragraph, el: Tag, color: RGBColor = None):
    """Copy inline children of `el` (bold / italic / code / text) into `par`."""
    for child in el.children:
        if isinstance(child, NavigableString):
            run = par.add_run(str(child))
            if color:
                run.font.color.rgb = color
        elif isinstance(child, Tag):
            name = child.name
            if name in ("b", "strong"):
                add_runs_bold(par, child)
            elif name in ("i", "em"):
                add_runs_italic(par, child)
            elif name == "code":
                run = par.add_run(child.get_text())
                run.font.name = "Consolas"
                run.font.size = Pt(9)
                if color:
                    run.font.color.rgb = color
            else:
                add_runs(par, child, color)


def add_runs_bold(par, el):
    for child in el.children:
        if isinstance(child, NavigableString):
            par.add_run(str(child)).bold = True
        elif isinstance(child, Tag):
            add_runs_bold(par, child) if child.name in ("b", "strong") \
                else add_runs(par, child)


def add_runs_italic(par, el):
    for child in el.children:
        if isinstance(child, NavigableString):
            par.add_run(str(child)).italic = True
        elif isinstance(child, Tag):
            add_runs_italic(par, child) if child.name in ("i", "em") \
                else add_runs(par, child)


def class_color(el: Tag):
    if "ok" in el.get("class", []):
        return GREEN
    if "miss" in el.get("class", []):
        return RED
    return None


def shade(cell, hexcolor: str):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(shd)


def emit_table(tbl: Tag):
    rows = tbl.find_all("tr")
    ncols = max(len(r.find_all(["th", "td"])) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"])
        for c, td in enumerate(cells):
            cell = table.cell(r, c)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            if td.get("class") and "num" in td.get("class"):
                par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            add_runs(par, td, class_color(td))
            if td.name == "th":
                shade(cell, "EEF1F5")
                for run in par.runs:
                    run.bold = True
    # repeat header row on page breaks
    trPr = table.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def emit_images(figs_div: Tag):
    """Two figures side by side in a borderless 2-column table."""
    cells = figs_div.find_all("div", recursive=False)
    table = doc.add_table(rows=1, cols=len(cells))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, cell_div in enumerate(cells):
        cell = table.cell(0, i)
        par = cell.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img = cell_div.find("img")
        src = img["src"]
        tmp = None
        if src.startswith("data:"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(base64.b64decode(src.split(",", 1)[1]))
            tmp.close()
            src = tmp.name
        par.add_run().add_picture(src, width=Cm(8.2))
        cap = cell_div.find(class_="cap")
        if cap:
            cpar = cell.add_paragraph()
            cpar.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run_src in cap.children:
                if isinstance(run_src, NavigableString):
                    r = cpar.add_run(str(run_src))
                    r.italic = True
                    r.font.size = Pt(8.5)
                    r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            cpar.paragraph_format.space_before = Pt(2)
        if tmp:
            os.unlink(tmp.name)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --- walk the body ----------------------------------------------------------
body = soup.body
for el in body.children:
    if not isinstance(el, Tag):
        continue
    name = el.name

    if name == "h1":
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(el.get_text(" ", strip=True))
        run.bold = True
        run.font.size = Pt(16)
        p.paragraph_format.space_after = Pt(2)

    elif "authors" in el.get("class", []):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(el.get_text())
        run.italic = True
        run.font.size = Pt(10.5)
        p.paragraph_format.space_after = Pt(10)

    elif name == "h2":
        p = doc.add_paragraph()
        run = p.add_run(el.get_text())
        run.bold = True
        run.font.size = Pt(11.6)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True

    elif name == "h3":
        p = doc.add_paragraph()
        run = p.add_run(el.get_text())
        run.bold = True
        run.font.size = Pt(10.4)
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True

    elif name == "p":
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, el)

    elif name in ("ul", "ol"):
        for i, li in enumerate(el.find_all("li", recursive=False), 1):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.7)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            prefix = f"{i}. " if name == "ol" else "\u2022 "
            p.add_run(prefix)
            add_runs(p, li)

    elif name == "table":
        emit_table(el)

    elif name == "div" and "figs" in el.get("class", []):
        emit_images(el)


doc.save(OUT_PATH)
print("wrote", OUT_PATH, os.path.getsize(OUT_PATH), "bytes")
