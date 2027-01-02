"""Word version of the paper, made from the same LaTeX source (sections/*.tex and tab_*.tex).  Needs pandoc and python-docx."""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
S = HERE / "sections"
read = lambda n: (S / f"{n}.tex").read_text()
main = (HERE / "main.tex").read_text()
TITLE = re.search(r"\\title\{(.+?)\}\n", main).group(1)
body = "\n".join(read(n) for n in ("intro", "related", "model", "method", "setup", "results", "limits"))
for f in HERE.glob("tab_*.tex"):
    body = body.replace(f"\\input{{{f.stem}}}", f.read_text())
abstract = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", read("abstract"), re.S).group(1).strip()
keywords = re.search(r"\\begin\{keywords\}(.+?)\\end\{keywords\}", read("abstract"), re.S).group(1).strip()
refs = re.findall(r"\\bibitem\{(\w+)\} (.+)", read("references"))
num = {k: i + 1 for i, (k, _) in enumerate(refs)}
used = {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", body) for k in m.split(",")}
assert used == set(num), (used ^ set(num))


def cite(t):
    return re.sub(r"\\cite\{([^}]+)\}", lambda m: ", ".join(f"[{num[k.strip()]}]" for k in m.group(1).split(",")), t)


# numbers of sections, equations, figures and tables, in order of appearance
lab, sec, sub = {}, 0, 0
ROMAN = "0 I II III IV V VI VII VIII IX X XI".split()
eq = fig = tab = 0


def number(m):
    global sec, sub, eq, fig, tab
    t = m.group(0)
    if t.startswith("\\section"):
        sec, sub = sec + 1, 0
        cur = ROMAN[sec]
        l = re.search(r"\\label\{([^}]+)\}", t)
        if l:
            lab[l.group(1)] = cur
        return re.sub(r"\\section\{(.+)\}", lambda q: "\\section{%s. %s}" % (cur, q.group(1)), re.sub(r"\\label\{[^}]+\}", "", t))
    if t.startswith("\\subsection"):
        sub += 1
        l = re.search(r"\\label\{([^}]+)\}", t)
        if l:
            lab[l.group(1)] = f"{ROMAN[sec]}-{chr(64 + sub)}"
        return re.sub(r"\\subsection\{(.+)\}", lambda q: "\\subsection{%s. %s}" % (chr(64 + sub), q.group(1)), re.sub(r"\\label\{[^}]+\}", "", t))
    kind = re.match(r"\\begin\{(\w+)", t).group(1)
    l = re.search(r"\\label\{([^}]+)\}", t)
    t = re.sub(r"\\label\{[^}]+\}", "", t)
    if kind in ("equation", "align"):
        eq += 1
        lab[l.group(1)] = str(eq)
        t = t.replace("\\nonumber", "")
        inner = re.search(r"\\begin\{\w+\}(.+)\\end", t, re.S).group(1).strip()
        if kind == "align":
            inner = "\\begin{array}{l}" + inner.replace("&", "") + "\\end{array}"
        return "\n$$" + inner + "$$\n\nEQNO%d\n\n" % eq
    if kind == "figure":
        fig += 1
        lab[l.group(1)] = str(fig)
        img = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\.pdf\}", t).group(1)
        cap = caption(t)
        wide = "WIDE" if "figure*" in m.group(0) else ""
        return f"\n\n{wide}FIGSTART\n\n\\includegraphics{{{img}.png}}\n\nCAPFIG{fig}: {cap}\n\n{wide}FIGEND\n\n"
    if kind == "table":
        tab += 1
        lab[l.group(1)] = str(tab)
        cap = caption(t)
        inner = re.search(r"\\begin\{tabular\}.+?\\end\{tabular\}", t, re.S).group(0)
        note = t[t.index("\\end{tabular}") + 13:].replace("\\end{table}", "").replace("\\end{table*}", "").strip()
        wide = "WIDE" if "table*" in m.group(0) else ""
        return f"\n\n{wide}FIGSTART\n\nCAPTAB{tab}: {cap}\n\n{inner}\n\n{wide}FIGEND\n\n"
    if kind == "algorithm":
        lab[l.group(1)] = "1"
        steps = re.search(r"\\begin\{algorithmic\}\[1\](.+?)\\end\{algorithmic\}", t, re.S).group(1)
        out, depth = [], 0
        for s in re.findall(r"\\(STATE|REPEAT|UNTIL)(.*)", steps):
            if s[0] == "UNTIL":
                depth -= 1
                txt = "\\textbf{until} " + s[1].strip()[1:-1]
            elif s[0] == "REPEAT":
                txt = "\\textbf{repeat}"
            else:
                txt = s[1].strip()
            out.append(f"\\item {'ALGIN ' if depth else ''}{txt}")
            depth += s[0] == "REPEAT"
        return "\n\nALGHEAD \\textbf{Algorithm 1} Proposed scheduler, one TTI\n\n\\begin{enumerate}" + "\n".join(out) + "\\end{enumerate}\n\nALGEND\n\n"


def caption(t):
    i = t.index("\\caption{") + 9
    d, j = 1, i
    while d:
        d += {"{": 1, "}": -1}.get(t[j], 0)
        j += 1
    return t[i:j - 1]


body = re.sub(r"\\section\{.+|\\subsection\{.+|\\begin\{(equation|align|figure\*?|table\*?|algorithm)\}.+?\\end\{\1\}", number, body, flags=re.S if False else 0) if False else \
    re.sub(r"\\section\{[^\n]+|\\subsection\{[^\n]+|\\begin\{(equation|align|figure\*?|table\*?|algorithm)\}(?:.|\n)+?\\end\{\1\}", number, body)
body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({lab[m.group(1)]})", body)
body = re.sub(r"\\ref\{([^}]+)\}", lambda m: lab[m.group(1)], body)
body = cite(body).replace("\\IEEEPARstart{L}{ive}", "Live").replace("\\EOD", "")
body = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", body)
body = re.sub(r"\\PARstart\{(\w)\}\{(\w+)\}", r"\1\2", body)
body = re.sub(r"\\multicolumn\{2\}\{@\{\}l\}\{(.+?\})\}(?=\\\\)", r"\1 & ", body)
body = body.replace("@{}", "").replace(">{\\raggedright\\arraybackslash}", "")
body = re.sub(r"\$([+-]?[\d.]+)\\pm([\d.]+)\$", lambda m: f"{m.group(1).replace('-', '\u2212')}\u00a0\u00b1\u00a0{m.group(2)}", body).replace("$\\pm$", "\u00b1").replace("($\\pm$", "(\u00b1")
body = re.sub(r"\$-([\d.]+)\$", "\u2212\\1", body)
body = body.replace("\\cmidrule(lr)", "\\cmidrule")
for a, b in (("\\toprule", "\\hline"), ("\\midrule", "\\hline"), ("\\bottomrule", "\\hline")):
    body = body.replace(a, b)
body = re.sub(r"\\cmidrule\{[^}]+\}", "", body)
flat = "\\documentclass{article}\\usepackage{amsmath,graphicx}\\begin{document}\n" + body + "\n\\end{document}"
(HERE / "_flat.tex").write_text(flat)
raw = HERE / "_raw.docx"
subprocess.run(["pandoc", "_flat.tex", "-f", "latex", "-o", str(raw), "--resource-path", str(HERE)], check=True, cwd=HERE)

# ------------------------------------------------------------------------------------------------- layout with python-docx
d = Document(raw)
BLUE = RGBColor(0x00, 0x5B, 0x9A)


def font(st, name, size, bold=None, italic=None, color=None):
    st.font.name, st.font.size = name, Pt(size)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rf.attrib.pop(qn(a), None)
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    if color is not None:
        st.font.color.rgb = color


st = {x.name: x for x in d.styles}
st.setdefault('Heading 1', st.get('heading 1')); st.setdefault('Heading 2', st.get('heading 2'))
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if n in st:
        font(st[n], "Times New Roman", 10)
        f = st[n].paragraph_format
        f.space_before, f.space_after, f.line_spacing = Pt(0), Pt(4 if n != "Compact" else 1), 1.0
        f.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
font(st["Heading 1"], "Arial", 10.5, True, False, BLUE)
font(st["Heading 2"], "Arial", 9.5, True, True, BLUE)
for n, a in (("Heading 1", 10), ("Heading 2", 7)):
    f = st[n].paragraph_format
    f.space_before, f.space_after, f.keep_with_next = Pt(a), Pt(3), True

sec0 = d.sections[0]
sec0.page_width, sec0.page_height = Cm(21.0), Cm(29.7)
sec0.left_margin = sec0.right_margin = Cm(1.8)
sec0.top_margin, sec0.bottom_margin = Cm(2.0), Cm(2.0)
COL = (21.0 - 3.6 - 0.7) / 2


def sect(par, cols):
    """End a continuous section with `cols` columns at this paragraph."""
    ppr = par._p.get_or_add_pPr()
    s = OxmlElement("w:sectPr")
    t = OxmlElement("w:type"); t.set(qn("w:val"), "continuous"); s.append(t)
    for tag, src in (("w:pgSz", sec0._sectPr.find(qn("w:pgSz"))), ("w:pgMar", sec0._sectPr.find(qn("w:pgMar")))):
        e = OxmlElement(tag)
        for k, v in src.attrib.items():
            e.set(k, v)
        s.append(e)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), "397"); s.append(c)
    ppr.append(s)


def para_before(ref, text="", style="Normal"):
    p = ref.insert_paragraph_before("")
    p.style = st[style]
    if text:
        p.add_run(text)
    return p


def drop(p):
    p._p.getparent().remove(p._p)


# front matter
first = d.paragraphs[0]
p = para_before(first); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run(TITLE); r.font.name = "Arial"; r.font.size = Pt(19); r.bold = True; r.font.color.rgb = BLUE
p.paragraph_format.space_after = Pt(8)
p = para_before(first); r = p.add_run("FIRST A. AUTHOR, SECOND B. AUTHOR, AND THIRD C. AUTHOR"); r.bold = True; r.font.name = "Arial"; r.font.size = Pt(10)
p = para_before(first, "Department, Institution, City, Country"); p.runs[0].font.size = Pt(9)
p = para_before(first, "Corresponding author: First A. Author (e-mail: author@example.com)"); p.runs[0].font.size = Pt(9); p.paragraph_format.space_after = Pt(8)


def plain(t):
    t = cite(t).replace("~", " ").replace("\\%", "%").replace("``", "\u201c").replace("''", "\u201d").replace("---", "\u2014").replace("--", "\u2013")
    t = t.replace("\\'\\i", "\u00ed").replace("{\\'\\i}", "\u00ed").replace("\\'\\i", "\u00ed").replace("\\'e", "\u00e9").replace("\\'o", "\u00f3").replace("\\'i", "\u00ed").replace("\\&", "&")
    return re.sub(r"\s+", " ", t)


for head, txt in (("ABSTRACT  ", abstract), ("INDEX TERMS  ", keywords)):
    p = para_before(first)
    r = p.add_run(head); r.bold = True; r.font.name = "Arial"; r.font.size = Pt(9); r.font.color.rgb = BLUE
    p.add_run(plain(txt))
    p.paragraph_format.space_after = Pt(8)
sect(p, 1)

# markers -> sections, captions, numbered equations
alg = False
prev = None
for p in list(d.paragraphs):
    t = p.text.strip()
    if t.startswith("EQNO"):
        n = t[4:]
        q = prev._p
        om = q.find(qn("m:oMathPara"))
        if om is not None:   # inline math in a paragraph with a right tab carries the number
            m = om.find(qn("m:oMath"))
            q.remove(om)
            tabs = OxmlElement("w:tabs")
            for v, pos in (("center", COL / 2), ("right", COL)):
                e = OxmlElement("w:tab"); e.set(qn("w:val"), v); e.set(qn("w:pos"), str(int(pos / 2.54 * 1440))); tabs.append(e)
            prev._p.get_or_add_pPr().append(tabs)
            prev.alignment = WD_ALIGN_PARAGRAPH.LEFT
            prev.add_run("\t"); q.append(m); prev.add_run(f"\t({n})")
            prev.paragraph_format.space_before = prev.paragraph_format.space_after = Pt(5)
        drop(p)
        continue
    if t.startswith("ALGHEAD"):
        for r in p.runs:
            r.text = r.text.replace("ALGHEAD ", "").replace("ALGHEAD", "")
        alg = True
    elif t == "ALGEND":
        alg = False
        b = OxmlElement("w:pBdr"); e = OxmlElement("w:top")
        for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "444444")):
            e.set(qn(f"w:{k}"), v)
        b.append(e); p._p.get_or_add_pPr().append(b)
        for r in p.runs:
            r.text = ""
        continue
    elif alg and t.startswith("ALGIN"):
        for r in p.runs:
            r.text = r.text.replace("ALGIN ", "\u2003").replace("ALGIN", "\u2003")
    if t in ("WIDEFIGSTART", "FIGSTART", "WIDEFIGEND", "FIGEND"):
        for r in p.runs:
            r.text = ""
        if t == "WIDEFIGSTART":
            sect(p, 2)
        elif t == "WIDEFIGEND":
            sect(p, 1)
        else:
            drop(p)
            continue
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(4)
        continue
    m = re.match(r"CAP(FIG|TAB)(\d+): ", t)
    if m:
        k = m.group(0)
        lead = ("FIGURE " if m.group(1) == "FIG" else "TABLE ") + m.group(2) + ". "
        run = p.runs[0]
        acc = ""
        for r in p.runs:      # remove the marker, which may be split over runs
            need = len(k) - len(acc)
            if need <= 0:
                break
            acc += r.text[:need]
            r.text = r.text[need:]
        new = OxmlElement("w:r")
        run._r.addprevious(new)
        from docx.text.run import Run
        rr = Run(new, p); rr.text = lead; rr.bold = True; rr.font.name = "Arial"; rr.font.color.rgb = BLUE
        for r in p.runs:
            r.font.size = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = m.group(1) == "TAB"
        p.paragraph_format.space_after = Pt(6 if m.group(1) == "FIG" else 3)
    if p._p.findall(".//" + qn("w:drawing")):
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prev = p

WIDE_IMG = ("fig_ablation", "fig_baselines")
names = re.findall(r"\\includegraphics\{figures/(\w+)\.png\}", flat)
for shape, n in zip(d.inline_shapes, names):
    w = Cm(16.6) if n in WIDE_IMG else Cm(COL)
    shape.height = int(shape.height * w / shape.width)
    shape.width = w
    shape._inline.docPr.set("descr", n.replace("fig_", "Figure: "))


def border(cell, side, sz):
    tc = cell._tc.get_or_add_tcPr()
    b = tc.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tc.append(b)
    e = OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", str(sz)), ("color", "444444")):
        e.set(qn(f"w:{k}"), v)
    b.append(e)


WIDTHS = {}   # table number -> relative column widths
for i, t in enumerate(d.tables):
    ncol = len(t.columns)
    wide = ncol >= 7
    total = 17.3 if wide else COL
    lead = {7: 0.15}.get(ncol) if i == 0 else None
    text = [max(len(c.text) for c in col.cells) for col in t.columns]
    w = [max(min(x, 60), 9 if i == 0 else 4) ** (0.75 if wide else 0.85) for x in text]
    if i == 0:
        w[-1] = max(w) * 0.62
    if ncol >= 10:
        w[0] *= 1.0
        rest = sum(w[1:])
        first = {13: 3.4, 11: 3.7}.get(ncol, 3.5)
        w = [w[0]] + [(1.75 if ncol == 11 and ci in (2, 7) else 1.0) for ci, x in enumerate(w[1:], 1)]
        rest = sum(w[1:])
        w = [first] + [(total - first) * x / rest for x in w[1:]]
    elif i:
        first = {5: 2.6 if len(t.rows) < 7 else 1.75, 8: 5.0}.get(ncol)
        if ncol == 5:
            w = [w[0]] + [1.0] * 4
        if first:
            rest = sum(w[1:])
            w = [first] + [(total - first) * x / rest for x in w[1:]]
    w = [total * x / sum(w) for x in w]
    t.autofit = False
    pr = t._tbl.tblPr
    for old in pr.findall(qn("w:tblLayout")):
        pr.remove(old)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); pr.append(lay)
    mar = pr.find(qn("w:tblCellMar"))
    if mar is not None:
        pr.remove(mar)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "45"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tw = pr.find(qn("w:tblW"))
    if tw is None:
        tw = OxmlElement("w:tblW"); pr.append(tw)
    tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(total / 2.54 * 1440)))
    look = pr.find(qn("w:tblLook"))
    look.addprevious(mar) if look is not None else pr.append(mar)
    for g, x in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), w):
        g.set(qn("w:w"), str(int(x / 2.54 * 1440)))
    for ri, row in enumerate(t.rows):
        trp = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trp.append(cs)
        for ci, tc in enumerate(row._tr.tc_lst):
            from docx.table import _Cell
            c = _Cell(tc, t)
            gs = tc.tcPr.find(qn("w:gridSpan")) if tc.tcPr is not None else None
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.keep_with_next = not wide and ri < len(t.rows) - 1 or wide and ri < 2
                if p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY or p.alignment is None:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(7.5)
                for mr in p._p.iter(qn("m:r")):
                    rp = mr.find(qn("w:rPr"))
                    if rp is None:
                        rp = OxmlElement("w:rPr"); mr.insert(1 if mr.find(qn("m:rPr")) is not None else 0, rp)
                    for tag in ("w:rFonts", "w:sz"):
                        e = OxmlElement(tag)
                        if tag == "w:sz":
                            e.set(qn("w:val"), "15")
                        else:
                            e.set(qn("w:ascii"), "Cambria Math"); e.set(qn("w:hAnsi"), "Cambria Math")
                        rp.append(e)
            if ri == 0:
                border(c, "top", 8)
            if ri == len(t.rows) - 1:
                border(c, "bottom", 8)
            j = sum(int((x.tcPr.find(qn("w:gridSpan")).get(qn("w:val"))) if x.tcPr is not None and x.tcPr.find(qn("w:gridSpan")) is not None else 1) for x in row._tr.tc_lst[:ci])
            n = int(gs.get(qn("w:val"))) if gs is not None else 1
            c.width = Cm(sum(w[j:j + n]))
    # header rule: below the last header row (the first row whose second cell starts with a number comes after it)
    for ri, row in enumerate(t.rows):
        if ri and (re.match(r"[\d\u2212\-+\u2013$]", row.cells[1].text.strip()) or i == 0 or not row.cells[1].text.strip()):
            for tc in t.rows[ri - 1]._tr.tc_lst:
                border(_Cell(tc, t), "bottom", 5)
            break

# formula size: 10 pt in the text (tables have set their own size above)
for mr in d.element.body.iter(qn("m:r")):
    if mr.find(qn("w:rPr")) is None:
        rp = OxmlElement("w:rPr"); mr.insert(1 if mr.find(qn("m:rPr")) is not None else 0, rp)
        e = OxmlElement("w:rFonts"); e.set(qn("w:ascii"), "Cambria Math"); e.set(qn("w:hAnsi"), "Cambria Math"); rp.append(e)
        e = OxmlElement("w:sz"); e.set(qn("w:val"), "20"); rp.append(e)
# conclusion ends the numbered part; references
h = d.add_paragraph("REFERENCES"); h.style = st["Heading 1"]
for i, (_, r) in enumerate(refs, 1):
    p = d.add_paragraph(); p.style = st["Normal"]
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.7), Cm(-0.7)
    p.paragraph_format.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.7))
    parts = re.split(r"\\emph\{([^}]+)\}", plain(r))
    p.add_run(f"[{i}]\t")
    for j, x in enumerate(parts):
        q = p.add_run(x); q.italic = j % 2 == 1
    for q in p.runs:
        q.font.size = Pt(8)
last = d.sections[-1]._sectPr
c = last.find(qn("w:cols"))
if c is None:
    c = OxmlElement("w:cols"); last.append(c)
c.set(qn("w:num"), "2"); c.set(qn("w:space"), "397")
ty = OxmlElement("w:type"); ty.set(qn("w:val"), "continuous"); last.insert(0, ty)
# page numbers
fp = d.sections[-1].footer.paragraphs[0] if d.sections[-1].footer.paragraphs else d.sections[-1].footer.add_paragraph()
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    if kind:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
    else:
        e = OxmlElement("w:instrText"); e.text = txt
    r._r.append(e)
# put the children of the property elements into the order the schema asks for
ORDER = {
    "w:tblPr": "tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription",
    "w:tcPr": "cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark",
    "w:pPr": "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange",
    "w:style": "name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr",
}
from lxml import etree
for root in (d.element, d.styles.element):
    for tag, order in ORDER.items():
        rank = {qn("w:" + n): i for i, n in enumerate(order.split())}
        for e in list(root.iter(qn(tag))):
            e.text = None
            kids = sorted(list(e), key=lambda c: rank.get(c.tag, 99))
            for c in kids:
                e.remove(c)
            for c in kids:
                e.append(c)
    for e in root.iter(qn("m:rPr")):   # nor/sty/scr order
        rank = {qn("m:" + n): i for i, n in enumerate("lit nor scr sty brk aln".split())}
        kids = sorted(list(e), key=lambda c: rank.get(c.tag, 9))
        for c in kids:
            e.remove(c); e.append(c)
    for tag, order in (("m:dPr", "begChr sepChr endChr grow shp ctrlPr"), ("m:mcPr", "count mcJc")):
        rank = {qn("m:" + n): i for i, n in enumerate(order.split())}
        for e in list(root.iter(qn(tag))):
            for c in sorted(list(e), key=lambda c: rank.get(c.tag, 9)):
                e.remove(c); e.append(c)
    for e in root.iter(qn("m:rPr")):
        names = [c.tag for c in e]
        if qn("m:nor") in names or names.count(qn("m:sty")) > 1:   # "normal text" excludes a style
            for c in e.findall(qn("m:sty"))[0 if qn("m:nor") in names else 1:]:
                e.remove(c)
    for e in root.iter(qn("w:pgMar")):
        for a, v in (("gutter", "0"), ("header", "708"), ("footer", "708")):
            e.set(qn("w:" + a), v)
    for e in root.iter(qn("w:rPr")):
        e.text = None
        for c in e:
            c.tail = None
KEEP = [qn(x) for x in ("w:defaultTabStop", "w:characterSpacingControl", "w:footnotePr", "w:endnotePr", "w:compat", "m:mathPr", "w:themeFontLang", "w:clrSchemeMapping", "w:decimalSymbol", "w:listSeparator")]
for z in list(d.settings.element):
    if z.tag not in KEEP:
        d.settings.element.remove(z)
for z in sorted(list(d.settings.element), key=lambda z: KEEP.index(z.tag)):
    d.settings.element.remove(z); d.settings.element.append(z)
for part in d.part.package.iter_parts():
    if str(part.partname).endswith("numbering.xml"):
        for i, e in enumerate(part.element.iter(qn("w:nsid"))):
            e.set(qn("w:val"), f"{0x1A990000 + i:08X}")
d.core_properties.title, d.core_properties.author = TITLE, ""
d.save(HERE / "main.docx")
raw.unlink(); (HERE / "_flat.tex").unlink()
print("main.docx written;", len(refs), "references,", eq, "equations,", fig, "figures,", tab, "tables")
