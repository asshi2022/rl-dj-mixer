"""Builds a report .docx on the department's template, using only the template's styles.

Text markup: ``[[key]]`` or ``[[key1,key2]]`` is a citation, numbered in order of appearance;
``*text*`` is italic; ``{{text}}`` is a highlighted blank for the author to fill in.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
MARK = re.compile(r"(\[\[.+?\]\]|\{\{.+?\}\}|\*[^*]+\*)")


# ---- formulas (Office math)
def _esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mr(t, plain=False):
    pr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{pr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
            f'<w:sz w:val="28"/></w:rPr><m:t xml:space="preserve">{_esc(t)}</m:t></m:r>')


def sub(b, s):
    return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"


def sup(b, s):
    return f"<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>"


def frac(a, b):
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def total(under, e):
    return ('<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/>'
            f"</m:naryPr><m:sub>{under}</m:sub><m:sup/><m:e>{e}</m:e></m:nary>")


class Report:
    def __init__(self, template: Path, sources: dict[str, str]):
        self.d = docx.Document(str(template))
        self.sources, self.cited, self.heads = sources, [], []
        self.body = self.d.element.body
        self._bookmark = 900
        first = next(p for p in self.d.paragraphs if p.text.strip() == "ВСТУП")._p
        drop = False
        for el in list(self.body):
            drop = drop or el is first
            if drop and el.tag != qn("w:sectPr"):
                self.body.remove(el)
        # chapters start a page themselves, so the template's break after the contents goes
        sdt = next(e for e in self.body if e.tag == qn("w:sdt"))
        for el in list(sdt.itersiblings()):
            if el.tag == qn("w:p"):
                self.body.remove(el)

    # ---- title page
    def title(self, replacements: dict[int, str]):
        for i, text in replacements.items():
            p = self.d.paragraphs[i]
            runs = [r for r in p.runs]
            breaks = [r._r for r in runs if r._r.find(qn("w:br")) is not None]
            for r in runs[1:]:
                r._r.getparent().remove(r._r)
            runs[0].text = ""
            self._inline(p, text, like=runs[0])
            for b in breaks:  # the template's page break after the title page
                p._p.append(b)

    # ---- text
    def _cite(self, keys):
        nums = []
        for k in keys.split(","):
            k = k.strip()
            if k not in self.sources:
                raise KeyError(k)
            if k not in self.cited:
                self.cited.append(k)
            nums.append(self.cited.index(k) + 1)
        return "[" + ", ".join(map(str, sorted(nums))) + "]"

    def _inline(self, p, text, size=None, bold=None, like=None):
        text = text.replace(" %", "\u00a0%")  # a number and its % stay on one line
        for part in MARK.split(text):
            if not part:
                continue
            kind = part[:2]
            t = (self._cite(part[2:-2]) if kind == "[[" else part[2:-2] if kind == "{{"
                 else part[1:-1] if part[0] == "*" and len(part) > 2 else part)
            r = p.add_run(t)
            if like is not None and like._r.rPr is not None:
                if r._r.rPr is not None:
                    r._r.remove(r._r.rPr)
                r._r.insert(0, copy.deepcopy(like._r.rPr))
            if kind == "{{":
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            if part[0] == "*" and len(part) > 2:
                r.italic = True
            if size:
                r.font.size = Pt(size)
            if bold:
                r.bold = True

    def _para(self, style, text=""):
        p = self.d.add_paragraph(style=self.d.styles[style])
        self._inline(p, text)
        return p

    def text(self, *paragraphs):
        for t in paragraphs:
            self._para("Main_Text", " ".join(t.split()))

    def bullets(self, *items):
        for t in items:
            self._para("Marked_List", " ".join(t.split()))

    def _toc_mark(self, p, text, level):
        name = f"_Toc{212130000 + len(self.heads)}"
        self._bookmark += 1
        a, b = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
        for e in (a, b):
            e.set(qn("w:id"), str(self._bookmark))
        a.set(qn("w:name"), name)
        p._p.insert(1 if p._p.pPr is not None else 0, a)
        p._p.append(b)
        self.heads.append((level, text, name))

    def chapter(self, text):
        p = self.d.add_paragraph(style=self.d.styles["Heading 2"])
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = True
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r._r.rPr.rFonts.set(qn("w:cs"), "Times New Roman")
        r.font.color.rgb = RGBColor(0, 0, 0)
        self._toc_mark(p, text, 1)

    def section(self, text):
        p = self._para("Header_Level_2", text)
        self._outline(p, 1)
        self._toc_mark(p, text, 2)

    def subsection(self, text):
        p = self._para("Header_Level_3", text)
        self._outline(p, 2)
        self._toc_mark(p, text, 3)

    @staticmethod
    def _outline(p, level):
        p.paragraph_format.keep_with_next = True
        o = OxmlElement("w:outlineLvl")
        o.set(qn("w:val"), str(level))
        p._p.get_or_add_pPr().append(o)

    # ---- figures, tables, formulas
    def figure(self, path, caption, width=15.5, alt=None):
        p = self.d.add_paragraph(style=self.d.styles["Figure_Title"])
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.line_spacing = 1.0
        pic = p.add_run().add_picture(str(path), width=Cm(width))
        pic._inline.docPr.set("descr", alt or caption)
        c = self._para("Figure_Title", caption)
        c.paragraph_format.space_after = Pt(8)

    def table(self, caption, header, rows, widths, size=11):
        c = self._para("Figure_Title", caption)
        c.alignment = WD_ALIGN_PARAGRAPH.LEFT
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_before = Pt(6)
        t = self.d.add_table(rows=0, cols=len(header), style=self.d.styles["Table Grid"])
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for k, row in enumerate([header, *rows]):
            cells = t.add_row().cells
            for cell, text, w in zip(cells, row, widths):
                cell.width = Cm(w)
                p = cell.paragraphs[0]
                p.style = self.d.styles["Main_Text"]
                f = p.paragraph_format
                f.first_line_indent, f.line_spacing = Cm(0), 1.0
                f.space_before = f.space_after = Pt(2)
                f.alignment = WD_ALIGN_PARAGRAPH.CENTER if k == 0 else WD_ALIGN_PARAGRAPH.LEFT
                self._inline(p, " ".join(text.split()), size=size, bold=k == 0)
                if k == 0:
                    cell._tc.get_or_add_tcPr().append(parse_xml(
                        f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="EAF3FE"/>'))
            tr = t.rows[-1]._tr.get_or_add_trPr()
            tr.append(OxmlElement("w:cantSplit"))
            if k == 0:
                tr.append(OxmlElement("w:tblHeader"))
        gap = self.d.add_paragraph(style=self.d.styles["Main_Text"])
        gap.paragraph_format.line_spacing = 0.6

    def formula(self, omml, number):
        """Centred formula with its number at the right margin (borderless table)."""
        t = self.d.add_table(rows=1, cols=2)
        t.autofit = False
        for cell, w in zip(t.rows[0].cells, (14.2, 1.7)):
            cell.width = Cm(w)
        left, right = (c.paragraphs[0] for c in t.rows[0].cells)
        for p in (left, right):
            p.style = self.d.styles["Main_Text"]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
        left._p.append(parse_xml(f'<m:oMathPara {M} {nsdecls("w")}><m:oMath>{omml}</m:oMath></m:oMathPara>'))
        right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        right.add_run(f"({number})")

    def references(self):
        for k in self.cited:
            p = self._para("References", self.sources[k])
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # ---- contents
    def contents(self, pages: dict[str, int]):
        """Rewrite the template's contents field with our headings. ``pages``: bookmark ->
        page; Word recalculates them when the field is updated."""
        sdt = next(e for e in self.body if e.tag == qn("w:sdt"))
        box = sdt.find(qn("w:sdtContent"))
        paras = box.findall(qn("w:p"))
        for p in paras[1:]:
            box.remove(p)
        font = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b w:val="0"/><w:bCs w:val="0"/>{i}<w:noProof/><w:sz w:val="{s}"/><w:szCs w:val="{s}"/>'

        def run(inner, s=26, i=""):
            return f"<w:r><w:rPr>{font.format(s=s, i=i)}</w:rPr>{inner}</w:r>"

        def fld(kind):
            return run(f'<w:fldChar w:fldCharType="{kind}"/>')
        for k, (level, text, name) in enumerate(self.heads):
            start = (fld("begin") + run('<w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>')
                     + fld("separate")) if k == 0 else ""
            end = fld("end") if k == len(self.heads) - 1 else ""
            page = "<w:t>" + str(pages.get(name, "")) + "</w:t>"
            ref = '<w:instrText xml:space="preserve"> PAGEREF ' + name + ' \\h </w:instrText>'
            title = "<w:t>" + _esc(text) + "</w:t>"
            box.append(parse_xml(
                f'<w:p {nsdecls("w")}><w:pPr><w:pStyle w:val="TOC2"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9016"/></w:tabs>'
                f'<w:spacing w:before="60"/><w:ind w:left="{(level - 1) * 280}"/></w:pPr>{start}'
                f'<w:hyperlink w:anchor="{name}" w:history="1">{run(title)}{run("<w:tab/>")}'
                f'{fld("begin")}{run(ref)}{fld("separate")}{run(page)}{fld("end")}</w:hyperlink>{end}</w:p>'))

    def page_numbers(self):
        s = self.d.sections[0]
        s.different_first_page_header_footer = True
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), ("t", "2"), ("end", None)):
            r = p.add_run()
            r.font.name, r.font.size = "Times New Roman", Pt(12)
            if kind == "t":
                r.text = text
            elif kind:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), kind)
                r._r.append(e)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = text
                r._r.append(e)

    def save(self, path: Path, pages_file: Path):
        pages = json.loads(pages_file.read_text(encoding="utf-8")) if pages_file.exists() else {}
        self.contents(pages)
        self.page_numbers()
        self.d.core_properties.title = ""
        self.d.save(str(path))
