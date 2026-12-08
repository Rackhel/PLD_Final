#!/usr/bin/env python3
"""Build the final report (Word .docx) in a two-column research-paper layout.

Needs python-docx. Tables 3 and 4 are filled from the result CSVs, so they always match
the saved results. Run from the project folder after make_figures.py:
    python final_report/build_report.py
"""
import os
import re
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt, Inches, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "final_report", "figures")
OUTFILE = os.path.join(ROOT, "final_report", "Final_Report_Model_Selection_Under_Covariate_Shift.docx")

SETS = {
    "Base": "results_v4/base", "Cubic": "results_v4/cubic", "Noisy": "results_v4/noisy",
    "Quintic": "results_v4/quintic", "Abalone": "results_real/abalone_shell",
    "Airfoil": "results_real/airfoil_frequency", "Power Plant": "results_real/powerplant_AT",
}
FONT = "Times New Roman"
BODY = 10
PAGE_W, MARGIN_LR, GAP = 8.5, 0.8125, 0.3125
TEXT_W = PAGE_W - 2 * MARGIN_LR
COL_W = (TEXT_W - GAP) / 2

doc = Document()

# ------------------------------------------------------------------ base styles
st = doc.styles["Normal"]
st.font.name = FONT
st.font.size = Pt(BODY)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
pf = st.paragraph_format
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.line_spacing = 1.0
pf.first_line_indent = Inches(0.17)
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def style_heading(name, size, before, after, italic=False):
    s = doc.styles[name]
    s.font.name = FONT
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.italic = italic
    s.font.color.rgb = RGBColor(0, 0, 0)
    rpr = s.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for t in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(t)) is not None:
            del rf.attrib[qn(t)]
    p = s.paragraph_format
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.keep_with_next = True
    p.first_line_indent = Inches(0)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.line_spacing = 1.0


style_heading("Heading 1", 12, 10, 5)
style_heading("Heading 2", 10.5, 7, 3)

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(MARGIN_LR)
sec.top_margin, sec.bottom_margin = Inches(1.0), Inches(1.0)
sec.footer_distance = Inches(0.5)


def set_cols(section, num):
    sp = section._sectPr
    cols = sp.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sp.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(GAP * 1440)))


def new_section(num_cols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, num_cols)
    return s


# page number footer
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.first_line_indent = Inches(0)
r = fp.add_run()
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
r.font.size = Pt(9)

# ------------------------------------------------------------------ inline markup
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")


def add_runs(p, text, size=None, italic=False, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, i, sup, sub = bold, italic, False, False
        if part.startswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("*"):
            part, i = part[1:-1], not italic
        elif part.startswith("^{"):
            part, sup = part[2:-1], True
        elif part.startswith("_{"):
            part, sub = part[2:-1], True
        run = p.add_run(part)
        run.bold, run.italic = b, i
        if sup:
            run.font.superscript = True
        if sub:
            run.font.subscript = True
        if size:
            run.font.size = Pt(size)
    return p


def para(text, indent=True, size=None, align=None, after=0, before=0, italic=False, keep=False):
    p = doc.add_paragraph()
    add_runs(p, text, size=size, italic=italic)
    p.paragraph_format.first_line_indent = Inches(0.17) if indent else Inches(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    if keep:
        p.paragraph_format.keep_with_next = True
    if align is not None:
        p.alignment = align
    return p


def runin(head, text):
    """Paragraph with a bold run-in heading."""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(3)
    rr = p.add_run(head + " ")
    rr.bold = True
    add_runs(p, text)
    return p


def bullets(items, numbered=False):
    for k, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(-0.15)
        p.paragraph_format.left_indent = Inches(0.27)
        p.paragraph_format.space_after = Pt(1.5)
        lead = f"{k}. " if numbered else "• "
        p.add_run(lead)
        add_runs(p, it)


def h1(t):
    doc.add_heading(t, level=1)


def h2(t):
    doc.add_heading(t, level=2)


# ------------------------------------------------------------------ OMML equations
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{esc(t)}</m:t></m:r>'


def fn(t):
    return mr(t, plain=True)


def frac(a, b):
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def sub(a, b):
    return f"<m:sSub><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"


def sup(a, b):
    return f"<m:sSup><m:e>{a}</m:e><m:sup>{b}</m:sup></m:sSup>"


def subsup(a, b, c):
    return f"<m:sSubSup><m:e>{a}</m:e><m:sub>{b}</m:sub><m:sup>{c}</m:sup></m:sSubSup>"


def rad(a):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{a}</m:e></m:rad>'


def nary(ch, lo, hi, body):
    hide = "" if hi else '<m:supHide m:val="1"/>'
    return (f'<m:nary><m:naryPr><m:chr m:val="{ch}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")


def paren(a, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{a}</m:e></m:d>'


def hat(a):
    return f'<m:acc><m:accPr><m:chr m:val="̂"/></m:accPr><m:e>{a}</m:e></m:acc>'


def limlow(a, b):
    return f"<m:limLow><m:e>{a}</m:e><m:lim>{b}</m:lim></m:limLow>"


EQN = [0]


def equation(omml, number=True):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(COL_W / 2), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Inches(COL_W - 0.02), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    p._p.append(parse_xml(f'<m:oMath {nsdecls("m", "w")}>{omml}</m:oMath>'))
    if number:
        EQN[0] += 1
        p.add_run(f"\t({EQN[0]})")
    return EQN[0]


# ------------------------------------------------------------------ figures and tables
def figure(path, width, caption, label):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    c = doc.add_paragraph()
    c.paragraph_format.first_line_indent = Inches(0)
    c.paragraph_format.space_before = Pt(2)
    c.paragraph_format.space_after = Pt(8)
    c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.keep_together = True
    rr = c.add_run(f"Figure {label}. ")
    rr.font.size = Pt(9)
    add_runs(c, caption, size=9)


def table_caption(label, caption):
    c = doc.add_paragraph()
    c.paragraph_format.first_line_indent = Inches(0)
    c.paragraph_format.space_before = Pt(6)
    c.paragraph_format.space_after = Pt(3)
    c.paragraph_format.keep_with_next = True
    c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.keep_together = True
    rr = c.add_run(f"Table {label}. ")
    rr.font.size = Pt(9)
    add_runs(c, caption, size=9)


def cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    for edge, sz in edges.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
        b.append(e)


def cell_margins(table, lr=50, tb=15):
    tblPr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for side, v in (("top", tb), ("bottom", tb), ("left", lr), ("right", lr)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblPr.append(m)


def booktabs(rows, widths, size=8, header_rows=1, align=None, midrules=(), bold_cells=None,
             rich=None, container=None):
    """rows: list of lists of str. widths in inches. rich[(r,c)] -> list of (text,bold)."""
    if container is None:
        t = doc.add_table(rows=len(rows), cols=len(widths))
    else:
        t = container.add_table(rows=len(rows), cols=len(widths))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    cell_margins(t)
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    for i, row in enumerate(rows):
        tr = t.rows[i]._tr
        trPr = tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        for j, txt in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            a = (align[j] if align else ("L" if j == 0 else "C"))
            p.alignment = {"L": WD_ALIGN_PARAGRAPH.LEFT, "C": WD_ALIGN_PARAGRAPH.CENTER,
                           "R": WD_ALIGN_PARAGRAPH.RIGHT}[a]
            if rich and (i, j) in rich:
                for seg, b in rich[(i, j)]:
                    rr = p.add_run(seg); rr.bold = b; rr.font.size = Pt(size)
            else:
                add_runs(p, txt, size=size, bold=(i < header_rows) or bool(bold_cells and (i, j) in bold_cells))
            edges = {}
            if i == 0:
                edges["top"] = 10
            if i == header_rows - 1:
                edges["bottom"] = 5
            if i == len(rows) - 1:
                edges["bottom"] = 10
            if i in midrules:
                edges["top"] = 4
            for e in ("top", "bottom", "left", "right"):
                edges.setdefault(e, 0)
            cell_border(cell, **edges)
    if container is None:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.first_line_indent = Inches(0)
    return t


def float_box(width=TEXT_W):
    """One-cell table floated to the top of the page across both columns (like figure*)."""
    t = doc.add_table(rows=1, cols=1)
    t.autofit = False
    tblPr = t._tbl.tblPr
    pp = OxmlElement("w:tblpPr")
    for k, v in (("leftFromText", "0"), ("rightFromText", "0"), ("topFromText", "0"),
                 ("bottomFromText", "220"), ("vertAnchor", "margin"), ("horzAnchor", "margin"),
                 ("tblpXSpec", "center"), ("tblpYSpec", "top")):
        pp.set(qn(f"w:{k}"), v)
    ov = OxmlElement("w:tblOverlap"); ov.set(qn("w:val"), "never")
    style = tblPr.find(qn("w:tblStyle"))
    pos = 1 if style is not None else 0
    tblPr.insert(pos, pp)
    tblPr.insert(pos + 1, ov)
    tw = tblPr.find(qn("w:tblW"))
    tw.set(qn("w:w"), str(int(width * 1440))); tw.set(qn("w:type"), "dxa")
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    cell_margins(t, lr=0, tb=0)
    t._tbl.tblGrid.findall(qn("w:gridCol"))[0].set(qn("w:w"), str(int(width * 1440)))
    cell = t.cell(0, 0)
    cell.width = Inches(width)
    cell_border(cell, top=0, bottom=0, left=0, right=0)
    return cell


def _caption(p, kind, label, caption):
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.keep_together = True
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rr = p.add_run(f"{kind} {label}. ")
    rr.font.size = Pt(9)
    add_runs(p, caption, size=9)


def wide_figure(path, caption, label):
    cell = float_box()
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.add_run().add_picture(path, width=Inches(TEXT_W))
    c = cell.add_paragraph()
    c.paragraph_format.space_before = Pt(3)
    _caption(c, "Figure", label, caption)


def wide_table(label, caption, rows, widths, **kw):
    cell = float_box()
    c = cell.paragraphs[0]
    c.paragraph_format.space_after = Pt(3)
    _caption(c, "Table", label, caption)
    booktabs(rows, widths, container=cell, **kw)


# ------------------------------------------------------------------ data for tables
def load(kind):
    out = []
    for name, p in SETS.items():
        d = pd.read_csv(os.path.join(ROOT, p, f"{kind}.csv"))
        d.insert(0, "set", name)
        out.append(d)
    return pd.concat(out, ignore_index=True)


S = load("summary")
P = load("paired_vs_baselines")
P["res"] = np.where(P.ci_excludes_1, np.where(P.factor_A_over_B < 1, "b", "w"), "t")


def med(setn, crit, d, n):
    v = S[(S.set == setn) & (S.criterion == crit) & (S.delta == d) & (S.n == n)].median_ratio
    return float(v.iloc[0])


def counts(a, b, setn=None, shifted=True):
    s = P[(P.A == a) & (P.B == b)]
    s = s[s.delta > 0] if shifted else s[s.delta == 0]
    if setn:
        s = s[s.set == setn]
    return f"{(s.res == 'b').sum()}/{(s.res == 't').sum()}/{(s.res == 'w').sum()}"


# ================================================================== TITLE BLOCK (1 column)
set_cols(sec, 1)
tp = doc.add_paragraph()
tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
tp.paragraph_format.first_line_indent = Inches(0)
tp.paragraph_format.space_before = Pt(6)
tp.paragraph_format.space_after = Pt(4)
r = tp.add_run("Which Model-Selection Criterion Survives Covariate Shift?")
r.bold = True; r.font.size = Pt(14)
tp2 = doc.add_paragraph()
tp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
tp2.paragraph_format.first_line_indent = Inches(0)
tp2.paragraph_format.space_after = Pt(14)
r = tp2.add_run("Small-Sample Polynomial Degree Selection with AIC, BIC, VC Penalization, CV, and IWCV")
r.bold = True; r.font.size = Pt(12)
ap = doc.add_paragraph()
ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
ap.paragraph_format.first_line_indent = Inches(0)
ap.paragraph_format.space_after = Pt(18)
r = ap.add_run("Rackhel Fernando   Chen, Yung Yan   Chen, Kuan Chan")
r.font.size = Pt(12)

# ================================================================== BODY (2 columns)
new_section(2)

ah = doc.add_paragraph()
ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
ah.paragraph_format.first_line_indent = Inches(0)
ah.paragraph_format.space_after = Pt(6)
r = ah.add_run("Abstract"); r.bold = True; r.font.size = Pt(12)

ABSTRACT = [
    "Model-selection criteria are usually justified for training and deployment inputs drawn from the "
    "same distribution. We study how they choose polynomial degree when the input distribution shifts "
    "and only 20 to 80 training points are available. We compare AIC and BIC variants, the practical VC "
    "bound, fivefold cross-validation (CV), and importance-weighted cross-validation (IWCV) with exact "
    "weights, over 63 conditions with 300 repetitions each: four synthetic regression functions and "
    "three single-predictor UCI case studies, each at three shift strengths and three sample sizes. "
    "Performance is the regret ratio, the target error of the selected degree divided by the best of ten "
    "candidates.",
    "Even with exact weights, IWCV was distinguishable from CV in only 6 of 42 shifted conditions "
    "(better in 2, worse in 4), and its 90th-percentile regret was higher than CV's in 32. Under strong "
    "shift the weights retained 42–51% of the nominal sample. VC penalization had lower median "
    "regret than CV in 19 shifted conditions and higher in 6, but it held a similar advantage without "
    "shift (12 of 21 conditions). Its edge therefore reflects small-sample complexity control rather "
    "than robustness to shift. The VC penalty grows steeply with degree at small *n*, so it helped where "
    "the target rewarded simple fits and lost in every shifted Power Plant condition, where degree 2 or "
    "3 was needed. No single fixed degree was safe across settings.",
]
for k, t_ in enumerate(ABSTRACT):
    p = para(t_, indent=(k > 0), italic=True)
    p.paragraph_format.left_indent = Inches(0.1)
    p.paragraph_format.right_indent = Inches(0.1)

# ------------------------------------------------------------------ 1 Introduction
h1("1. Introduction")
para("A predictive model is often trained on data collected under one set of conditions and deployed "
     "under another. A model that relates ambient temperature to the output of a power plant may be "
     "fitted on a year of mixed weather and then used through a hot summer. When the distribution of the "
     "inputs changes while the conditional distribution of the response given the inputs stays fixed, "
     "the change is called *covariate shift* [12]. Covariate shift does not change the best possible "
     "predictor, but it changes which errors matter: mistakes in regions that are rare in training and "
     "common at deployment now dominate the target risk.", indent=False)
para("Model selection is where this bites first. Choosing the complexity of a model, such as the degree "
     "of a polynomial, trades approximation error against estimation error. Standard criteria make that "
     "trade-off on the training distribution. A high-degree polynomial fitted to a few points can look "
     "good on held-out training data yet extrapolate badly into the shifted region. Importance-weighted "
     "cross-validation (IWCV) [13] corrects the validation score toward the target distribution and is "
     "unbiased when the weights are exact. With small samples, however, the weighted score can be "
     "dominated by a few heavily weighted points [8, 9].")
para("This report asks a practical question: *when training samples are small and the inputs shift, "
     "which model-selection criterion should one trust?* We compare information criteria (AIC, AICc, BIC), "
     "the practical VC bound from structural risk minimization [4, 5, 17], ordinary fivefold CV, and "
     "IWCV in a controlled benchmark and three real-data case studies. Our contributions are:")
bullets([
    "A controlled comparison that places VC penalization alongside AIC/BIC, CV, and IWCV across training "
    "size and shift strength, with a no-shift control in every setting.",
    "Evidence that exact importance weighting rarely changes the median outcome of CV at "
    "*n* ≤ 80, while making the upper tail of regret heavier.",
    "Evidence that VC's advantage over CV is present without shift, together with an account of "
    "when it helps and when it hurts, based on the selected-degree distributions and the shape of the VC "
    "penalty.",
])

# ------------------------------------------------------------------ 2 Related work
h1("2. Related Work")
runin("Complexity penalties.",
      "AIC [1] and BIC [11] add a penalty on the number of parameters to the training error; AICc [6] "
      "corrects AIC for small samples. Structural risk minimization (SRM) instead bounds the prediction "
      "risk by the empirical risk multiplied by a factor that depends on the VC dimension and the sample "
      "size [17]. Cherkassky et al. [5] derived the practical form of this bound used here, and "
      "Cherkassky and Ma [3] found that VC-based selection was consistently better than AIC and "
      "comparable to BIC for regression on i.i.d. data. Those comparisons assume that training and test "
      "inputs share a distribution.")
runin("Model selection under covariate shift.",
      "Shimodaira [12] showed that weighting the log-likelihood by the density ratio "
      "*p*_{T}(*x*)/*p*_{S}(*x*) corrects estimation under covariate shift. Sugiyama and Müller [14] "
      "proposed a generalization-error estimator for model selection under shift, and Sugiyama et al. [13] "
      "introduced IWCV, which is unbiased for the target risk given the true weights. Kouw and Loog [9] "
      "showed that importance weights scale the variance and skewness of the weighted risk estimator, "
      "which can lead to poor hyperparameter choices when large weights are likely. Kouw et al. [8] "
      "proposed a control-variate correction to reduce the variance of IWCV.")
runin("Gap.",
      "We found no controlled comparison that places VC penalization alongside AIC/BIC and CV/IWCV "
      "across training size and shift strength. Our search was limited, so this is a statement about what "
      "we found, not proof that no such study exists. Shift-aware information criteria [12, 14] exist but "
      "are not tested here.")

# ------------------------------------------------------------------ 3 Problem and hypotheses
h1("3. Problem Setup and Hypotheses")
para("Let *p*_{S}(*x*) be the training (source) input density and *p*_{T}(*x*) the target density, with "
     "the same conditional distribution *p*(*y* | *x*) in both. For a polynomial of degree *d* fitted to "
     "*n* training points, the quantity we want to minimize is the target risk", indent=False)
equation(sub(mr("R"), mr("T")) + paren(mr("d")) + mr("=") +
         sub(mr("E"), mr("T")) + paren(sup(paren(mr("Y−") + sub(hat(mr("f")), mr("d")) + paren(mr("X"))), mr("2")), "[", "]"))
para("and the importance weight that links the two distributions is", indent=False)
equation(mr("w") + paren(mr("x")) + mr("=") + frac(sub(mr("p"), mr("T")) + paren(mr("x")),
                                                    sub(mr("p"), mr("S")) + paren(mr("x"))) + mr("."))
para("A criterion picks a degree *d̂* from the training sample alone. We score it by the *regret ratio*",
     indent=False)
equation(mr("ρ=") + frac(sub(mr("R"), mr("T")) + paren(hat(mr("d"))),
                          limlow(fn("min"), mr("1≤d≤10")) + mr(" ") + sub(mr("R"), mr("T")) + paren(mr("d"))) + mr(","))
para("computed within each repetition, so that *ρ* = 1 means the criterion picked the best of the ten "
     "candidates fitted to that sample. We study three exploratory hypotheses, formulated during the "
     "project and not pre-registered:", indent=False)
bullets([
    "**H1.** IWCV gives limited gains over ordinary CV at small *n*, because the importance weights "
    "concentrate on a few observations.",
    "**H2.** More conservative penalties (VC, BIC) lose less than CV under shift when the candidate family "
    "only approximates the true regression function.",
    "**H3.** No single fixed degree performs well across settings, sample sizes, and shift strengths.",
], numbered=False)

# ------------------------------------------------------------------ 4 Method
h1("4. Experimental Design")
h2("4.1. Candidate models")
para("All criteria choose among polynomial regressions of degree *d* ∈ {1, …, 10} in a single "
     "input, fitted by ordinary least squares. For numerical stability the design matrix uses a Legendre "
     "basis evaluated at *x*/4, which spans the same function space as the monomials. Real-data inputs are "
     "standardized before scaling.", indent=False)

h2("4.2. Synthetic settings")
para("Training inputs follow *X* ~ N(0, 1) and target inputs follow *X* ~ N(*δ*, 1) with "
     "*δ* ∈ {0, 0.5, 1}; *δ* = 0 is the no-shift control. Responses are *y* = *f*(*x*) + *ε* with "
     "Gaussian noise. The exact weight is", indent=False)
equation(mr("w") + paren(mr("x")) + mr("=") + fn("exp") + paren(mr("δx−") + frac(sup(mr("δ"), mr("2")), mr("2"))) + mr("."))
para("Table 1 lists the four regression functions (Figure 1). Base is a sine-plus-linear function "
     "outside the polynomial family; Noisy doubles its noise. Cubic and Quintic lie inside the family, "
     "with true degrees 3 and 5. Quintic was added so that a criterion biased toward low degrees cannot "
     "look good by default. Each condition uses 5,000 fresh target points to evaluate the risk.", indent=True)

figure(os.path.join(FIG, "fig1_design.png"), COL_W,
       "Synthetic design. (a) The three regression functions. (b) Training inputs come from N(0, 1); "
       "target inputs are shifted to N(*δ*, 1). Under shift, the target puts more mass where the training "
       "data are sparse and where the functions diverge from low-degree fits.", 1)

table_caption(1, "Settings. Synthetic functions use Gaussian noise; real-data cases use one predictor "
                 "from each UCI dataset, with the pool size *N* in parentheses.")
booktabs([
    ["Setting", "Relationship", "Noise / pool", "Role"],
    ["Base", "sin(1.5*x*) + 0.3*x*", "SD 0.3", "misspecified"],
    ["Noisy", "sin(1.5*x*) + 0.3*x*", "SD 0.6", "high noise"],
    ["Cubic", "0.3*x*^{3} − 0.5*x*", "SD 0.3", "true degree 3"],
    ["Quintic", "0.05*x*^{5} − 0.3*x*^{3} + 0.5*x*", "SD 0.3", "true degree 5"],
    ["Abalone [10]", "shell weight → rings", "(4,177)", "near-linear"],
    ["Airfoil [2]", "frequency → sound level", "(1,503)", "21 distinct *x*"],
    ["Power Plant [16]", "temperature → output", "(9,568)", "smooth, curved"],
], widths=[0.86, 1.28, 0.5, 0.64], size=7.5, midrules=(5,), align="LLCL")

h2("4.3. Real-data case studies")
para("Each real dataset is treated as a finite pool of *N* rows. Training rows are drawn uniformly "
     "without replacement. The target distribution tilts the same pool toward larger values of the "
     "predictor: with *t*_{i} the rank-based normal score of row *i*, the target probability is",
     indent=False)
equation(sub(mr("q"), mr("i")) + mr("=") + frac(fn("exp") + paren(mr("λ") + sub(mr("t"), mr("i"))),
                                              nary("∑", mr("j=1"), mr("N"), fn("exp") + paren(mr("λ") + sub(mr("t"), mr("j"))))) +
         mr(",  ") + sub(mr("w"), mr("i")) + mr("=N") + sub(mr("q"), mr("i")) + mr(","))
para("with *λ* ∈ {0, 0.5, 1}. Because the normal scores are standard normal, *λ* plays the same "
     "role as *δ* in the synthetic study. Recorded labels are unchanged, so only the input distribution "
     "moves. The weights are exact relative to the pool, not to any external population. Target risk is "
     "the *q*-weighted MSE over the pool rows not used for training. The Power Plant workbook [15, 16] contains "
     "five shuffled copies of the same rows; we use one. Airfoil frequency takes only 21 distinct values, "
     "so that case is a discrete-input case study.", indent=False)

h2("4.4. Criteria")
para("Table 2 lists the criteria. Here *R*_{emp} is the training MSE, *k* = *d* + 1 the number of "
     "coefficients, and *σ*^{2} the noise variance. The *known-noise* additive forms receive the true "
     "*σ*^{2}, information the other criteria lack; the *estimated-noise* forms use "
     "*σ̂*^{2} = *R*_{emp} *n*/(*n* − *k*) from the same sample. Real-data runs omit the known-noise "
     "forms. The VC criterion multiplies the training error by the practical bound [4, 5]", indent=False)
equation(sub(mr("R"), mr("emp")) +
         sup(paren(mr("1−") + rad(mr("p−p") + fn("ln") + mr("p+") + frac(fn("ln") + mr("n"), mr("2n"))), "(", ")"),
             mr("−1")) + mr(",  p=") + frac(mr("h"), mr("n")) + mr(","))
para("with VC dimension *h* = *d* + 1 and infinite penalty when the bracket is not positive. CV and IWCV "
     "share the same five folds. IWCV multiplies each held-out squared error by its exact weight:",
     indent=False)
equation(mr("IWCV") + paren(mr("d")) + mr("=") + frac(mr("1"), mr("n")) +
         nary("∑", mr("i=1"), mr("n"), sub(mr("w"), mr("i")) +
              sup(paren(sub(mr("y"), mr("i")) + mr("−") + subsup(hat(mr("f")), mr("d"), mr("(−κ(i))")) + paren(sub(mr("x"), mr("i")))), mr("2"))) + mr(","))
para("where *κ*(*i*) is the fold that holds out point *i*. Both CV variants fit each fold by unweighted "
     "least squares.", indent=False)

table_caption(2, "Compared criteria. Each criterion selects the degree that minimizes its score.")
booktabs([
    ["Criterion", "Score for degree *d*"],
    ["AIC, BIC", "*n* ln *R*_{emp} + 2*k*  /  + *k* ln *n*"],
    ["AICc", "AIC + 2*k*(*k* + 1)/(*n* − *k* − 1)"],
    ["AIC_{add}, BIC_{add}", "*R*_{emp} + (2 or ln *n*)(*k*/*n*)*σ*^{2}, known *σ*^{2}"],
    ["AIC_{est}, BIC_{est}", "same, with *σ̂*^{2} = *R*_{emp} *n*/(*n* − *k*)"],
    ["VC", "Eq. (6), *h* = *d* + 1"],
    ["CV", "5-fold held-out MSE"],
    ["IWCV", "5-fold weighted held-out MSE, Eq. (7)"],
    ["BESTFIX", "fixed degree with lowest median regret, chosen in hindsight (reference only)"],
], widths=[0.95, 2.33], size=7.5, midrules=(8,), align="LL")

h2("4.5. Procedure and statistics")
para("We cross training size *n* ∈ {20, 40, 80} with the three shift levels, giving nine "
     "conditions per setting and 63 in total, 42 of them shifted. Each condition runs 300 repetitions "
     "(seed 0). In each repetition every criterion sees the same training sample, all ten degrees are "
     "fitted, and each fit's target risk is computed. We report the median regret because high-degree "
     "extrapolation produces errors many orders of magnitude above the median, which would dominate a "
     "mean. Since a median can hide exactly such failures, we also report the 90th percentile and the "
     "distribution of selected degrees.", indent=False)
para("To compare two criteria A and B within a condition, we resample the 300 repetitions in pairs "
     "(2,000 bootstrap draws) and form a 95% interval for the difference in median log-regret. After "
     "exponentiation, an interval entirely below 1 favours A, one entirely above 1 favours B, and one "
     "covering 1 is *inconclusive*. The intervals are per-condition and unadjusted for multiple "
     "comparisons. Conditions share functions and datasets, so they are not independent tests. Weight "
     "concentration is measured by the Kish effective sample size [7]:")
equation(mr("ESS=") + frac(sup(paren(nary("∑", mr("i=1"), mr("n"), sub(mr("w"), mr("i")))), mr("2")),
                           nary("∑", mr("i=1"), mr("n"), subsup(mr("w"), mr("i"), mr("2")))) + mr("."))
para("BESTFIX picks, for each condition, the fixed degree with the lowest median regret. It uses the "
     "target results to make that choice, so it is an optimistic reference and not a usable method.",
     indent=True)

# ------------------------------------------------------------------ 5 Results
h1("5. Results")
h2("5.1. Shift raises regret for every criterion")
para("Figure 2 shows median regret against shift strength for VC, CV, IWCV, and the hindsight reference. "
     "With no shift, VC and CV stay within a factor of 1.8 of the per-repetition best everywhere except "
     "CV in Quintic at *n* = 40 (2.54). Shift raises regret in most settings, and most where the "
     "target region lies outside what a low-degree fit captures. In Base at *n* = 20, CV's median regret grows from "
     f"{med('Base','CV',0,20):.2f} to {med('Base','CV',1,20):.2f}, and in Noisy from "
     f"{med('Noisy','CV',0,20):.2f} to {med('Noisy','CV',1,20):.2f}. The well-specified Cubic setting is "
     "the exception: VC and CV stay at 1.00 throughout. Shift also widens the gap to the hindsight "
     "reference. In Base and Noisy under strong shift, a fixed degree 1 or 2 beats every criterion.",
     indent=False)


h2("5.2. IWCV versus CV (H1)")
para("Table 3 gives the strong-shift medians for all settings. IWCV with exact weights was "
     f"distinguishable from CV in only 6 of the 42 shifted conditions: better in 2 (one Noisy, one "
     f"Airfoil) and worse in 4 (two Cubic, two Power Plant; Figure 3, Table 4). Its largest median gains "
     f"were in Base at *n* = 20 and 40 ({med('Base','IWCV',1,20):.2f} versus {med('Base','CV',1,20):.2f}, "
     f"{med('Base','IWCV',1,40):.2f} versus {med('Base','CV',1,40):.2f}), and neither was "
     "distinguishable. Without shift all weights equal 1, so IWCV and CV coincide by construction.",
     indent=False)
para("The upper tail tells a clearer story than the median. Figure 5 plots the 90th-percentile regret of "
     "IWCV against CV for the 42 shifted conditions: IWCV's tail was heavier in 32 of them, by a median "
     "factor of 1.38. In Cubic at *δ* = 1 and *n* = 80, both medians are near 1, but the 90th percentile "
     "is 20.7 for CV and 1,228 for IWCV. The reason is visible in the degrees selected (Figure 4). In that "
     "condition IWCV chose degree 6 or higher in 19% of repetitions, CV in 9%, and VC never. Figure 6a "
     "shows how concentrated the weights are. At shift 0.5 the effective sample size is 78–81% of "
     "*n*; at shift 1 it falls to 42–51%, and slightly further as *n* grows.")
wide_figure(os.path.join(FIG, "fig2_regret_vs_shift.png"),
       "Median regret ratio (log scale) against shift strength for every setting (columns) and training "
       "size (rows). Each point is the median over 300 repetitions. Shift is *δ* for synthetic settings "
       "and the tilt *λ* for real-data cases. BESTFIX is chosen in hindsight with the target results. "
       "The vertical scales differ between panels.", 2)
T3CAP = ("Median regret ratio under the strongest shift (*δ* = 1 or *λ* = 1). Each cell lists "
         "*n* = 20 / 40 / 80. For each *n*, bold marks the lowest value among the five deployable "
         "criteria (ties included). BESTFIX is a hindsight reference; its degrees are in the last "
         "column.")
crit = ["AICc", "BIC_est", "VC", "CV", "IWCV"]
rows = [["Setting", "AICc", "BIC_{est}", "VC", "CV", "IWCV", "BESTFIX", "Degree"]]
rich = {}
for i, s in enumerate(SETS, start=1):
    vals = {c: [round(med(s, c, 1.0, n), 2) for n in (20, 40, 80)] for c in crit + ["BESTFIX"]}
    row = [s]
    for j, c in enumerate(crit, start=1):
        segs = []
        for k in range(3):
            best = min(vals[cc][k] for cc in crit)
            segs.append((f"{vals[c][k]:.2f}", vals[c][k] == best))
            if k < 2:
                segs.append((" / ", False))
        rich[(i, j)] = segs
        row.append("")
    row.append(" / ".join(f"{v:.2f}" for v in vals["BESTFIX"]))
    bd = S[(S.set == s) & (S.criterion == "BESTFIX") & (S.delta == 1.0)].sort_values("n").median_deg
    row.append(" / ".join(str(int(v)) for v in bd))
    rows.append(row)
wide_table(3, T3CAP, rows, widths=[0.78, 0.95, 0.95, 0.95, 0.95, 0.95, 0.9, 0.42], size=7.5, rich=rich,
         midrules=(5,))

h2("5.3. VC versus CV, with and without shift (H2)")
para("Across the 42 shifted conditions VC had lower median regret than CV in 19, was inconclusive in 17, "
     "and was worse in 6. All six losses are in Power Plant. The no-shift control changes how this "
     "result should be read: without any shift, VC already beat CV in 12 of 21 conditions and lost in 2 "
     "(Figure 3, Table 4). The settings where VC wins under shift (Quintic, Abalone, Noisy, Airfoil) are "
     "largely the settings where it already wins without shift. VC's advantage is therefore a "
     "small-sample property of the criterion that persists under shift, not a specific robustness to "
     "shift. In the misspecified Base setting, which H2 singles out, all six shifted VC–CV "
     "comparisons were inconclusive.", indent=False)
figure(os.path.join(FIG, "fig3_paired.png"), COL_W,
       "Outcomes of the paired bootstrap comparisons, pooled over settings. Numbers are condition counts. "
       "Without shift IWCV equals CV by construction. VC's advantage over CV is already present at zero "
       "shift.", 3)
para("VC also has the lightest tail. Its 90th-percentile regret was below CV's in 37 of the 42 shifted "
     "conditions. In Abalone at *λ* = 1, the 90th percentile was 1.7–5.7 for VC against "
     "37–187 for CV.")


wide_figure(os.path.join(FIG, "fig4_degrees.png"),
       "Distribution of selected degrees under the strongest shift at *n* = 80. Grey outlines show how "
       "often each degree was the per-repetition best. VC concentrates on low degrees and seldom goes "
       "above the best degree. CV and IWCV spread more mass onto degrees 6 and higher, which extrapolate "
       "badly. In Power Plant, VC's low-degree preference becomes underfitting.", 4)
h2("5.4. What the selected degrees reveal")
para("Figure 4 shows the full distribution of selected degrees under strong shift at *n* = 80, against "
     "the distribution of the per-repetition best degree. The VC penalty grows steeply with degree when "
     "*n* is small (Figure 6b). At *n* = 20 it multiplies the training error by 2.75 for a line and by "
     "42.7 for degree 10; at *n* = 80 the same factors are 1.61 and 2.96. VC therefore rarely selects "
     "high degrees, and its errors are mostly underfits.", indent=False)
para("This one property explains most of the pattern. In Abalone the best degree is 1 in 69–82% of "
     "repetitions, and VC selects degree 1 in about 80%. In Cubic it picks degree 3 in 97% of repetitions "
     "at *n* = 80. In Quintic the three criteria all have median degree 5 at *n* = 80, yet their median "
     "regrets differ (1.15, 1.83, 2.67). VC places 59% of its choices on degree 5 and almost none above it, "
     "whereas CV and IWCV spend 24–27% on degrees 6 or higher, which extrapolate poorly into the "
     "shifted region. In Power Plant the best degree is 2–4 and degree 1 is never best at "
     "*n* = 80, but VC still chooses degree 1 in 47% of repetitions, so it underfits and loses all six "
     "shifted comparisons. CV and IWCV match the hindsight degrees there (medians 2, 3, 3).")


figure(os.path.join(FIG, "fig5_tail.png"), COL_W,
       "90th-percentile regret of IWCV against CV in the 42 shifted conditions (log axes). Points above "
       "the dashed diagonal mean IWCV has the heavier upper tail; this holds in 32 of 42 conditions.", 5)
h2("5.5. Information criteria")
para("Estimating the noise variance from the same small sample hurts the additive criteria. In Base at "
     f"*δ* = 1 and *n* = 20, median regret was {med('Base','AIC_est',1,20):.2f} for AIC_{{est}} and "
     f"{med('Base','BIC_est',1,20):.2f} for BIC_{{est}}, against {med('Base','VC',1,20):.2f} for VC. On "
     f"Airfoil at *n* = 20 and *λ* = 1, BIC_{{est}} reached {med('Airfoil','BIC_est',1,20):.2f}. Across the "
     "42 shifted conditions, BIC_{est} beat CV in 10 and lost in 15, so conservatism by itself is not "
     "what makes VC work. AICc lost to CV in 17 shifted conditions and beat it in 6. VC beat AICc in 24 "
     "and lost in 6. Given the true noise variance, the additive BIC is VC's closest competitor: in the 24 "
     "shifted synthetic conditions VC beat it in 3 and was inconclusive in 21. That advantage is not "
     "available in practice.", indent=False)

h2("5.6. Fixed degrees (H3)")
para("The hindsight-best fixed degree under strong shift ranges from 1 (Base, Abalone) to 5 (Quintic), "
     "and it changes with *n* within a setting (Quintic 2, 5, 5; Power Plant 2, 3, 3). A degree that is "
     "safe in one setting fails badly in another. Fixed degree 2 has median regret 21–38 in Cubic "
     "under strong shift and 36 in Quintic at *n* = 80, while degree 1 is the best choice in Base. In only "
     "one shifted condition did any deployable criterion have a lower median than BESTFIX: Quintic at "
     "*δ* = 1 and *n* = 20, where the hindsight degree 2 is itself a poor fit (VC "
     f"{med('Quintic','VC',1,20):.2f}, AICc and BIC_{{add}} {med('Quintic','AICc',1,20):.2f}, BESTFIX "
     f"{med('Quintic','BESTFIX',1,20):.2f}).", indent=False)



table_caption(4, "Paired comparison outcomes per setting, as better / inconclusive / worse for the first "
                 "criterion. “No shift” covers 3 conditions per setting and “shifted” covers 6.")
t4 = [["Setting", "VC–CV no shift", "VC–CV shifted", "IWCV–CV shifted", "VC–IWCV shifted"]]
for s in SETS:
    t4.append([s, counts("VC", "CV", s, False), counts("VC", "CV", s), counts("IWCV", "CV", s),
               counts("VC", "IWCV", s)])
t4.append(["Total", counts("VC", "CV", None, False), counts("VC", "CV"), counts("IWCV", "CV"),
           counts("VC", "IWCV")])
booktabs(t4, widths=[0.74, 0.64, 0.64, 0.64, 0.64], size=7.5, midrules=(8,), bold_cells={(8, c) for c in range(5)})

figure(os.path.join(FIG, "fig6_mechanisms.png"), COL_W,
       "(a) Kish effective sample size of the importance weights as a fraction of *n*; markers show the "
       "median over the seven settings and bands span their range. (b) The VC penalty factor in Eq. (6) "
       "as a function of degree. At *n* = 20 it rises from 2.75 to 42.7.", 6)

# ------------------------------------------------------------------ 6 Discussion
h1("6. Discussion")
h2("6.1. The hypotheses")
table_caption(5, "Verdicts on the three exploratory hypotheses.")
booktabs([
    ["", "Verdict", "Main evidence"],
    ["H1", "Supported", "IWCV vs CV: 2 better, 36 inconclusive, 4 worse; heavier upper tail in 32/42; "
                        "ESS 42–51% of *n* at strong shift"],
    ["H2", "Partly; stated reason not supported", "VC beat CV in 19/42 shifted conditions but also in "
                        "12/21 without shift; no VC gain in misspecified Base; BIC_{est} not better than CV"],
    ["H3", "Supported", "Hindsight-best degree ranges from 1 to 5 and changes with *n*; fixed degree 2 "
                        "has regret 21–38 in Cubic"],
], widths=[0.3, 0.88, 2.1], size=7.5, align="LLL")

h2("6.2. Why exact weights do not rescue CV")
para("IWCV is unbiased, but model selection takes an argmin over ten noisy scores, so the variance of the "
     "score matters as much as its bias. At *n* = 20 each validation fold holds four points. Under strong "
     "shift the effective sample is about half the nominal one. The largest weights also fall on the "
     "largest inputs, which is exactly where a high-degree fit diverges. A few points therefore decide "
     "the score, and occasionally they make a wildly extrapolating degree look best. This is the "
     "variance mechanism described by Kouw and Loog [9]. Our results show it at the level of the selected "
     "degree: the median is unchanged and the tail gets heavier. We measured weight concentration "
     "alongside regret but did not manipulate it, so this is an interpretation rather than a tested "
     "cause.", indent=False)

h2("6.3. Why VC wins, and when it does not")
para("The practical VC bound acts as a strong prior toward simple models when *h*/*n* is not small. "
     "Under shift, the cost of an extrapolating high-degree fit rises sharply (Figure 4), so a criterion "
     "that rarely risks one keeps a light tail. This benefit does not come from knowing about the shift. "
     "VC already wins without shift, and it wins in a well-specified setting (Quintic) as often as in a "
     "misspecified one. Its failure mode is equally predictable: when the target needs moderate "
     "complexity, as in Power Plant, VC underfits at every sample size we tested. The comparison between "
     "VC and CV is therefore a question of whether the data at hand reward simplicity, and that cannot "
     "be read from the training sample alone.", indent=False)

h2("6.4. Practical implications")
para("For small samples (*n* ≤ 80) and an anticipated input shift, our results suggest three "
     "habits. These are scoped to univariate polynomial regression and to the shifts we tested.",
     indent=False)
bullets([
    "Do not expect importance weighting of the validation score alone to fix model selection. Check the "
    "effective sample size: below about half of *n*, the weighted score is noisy enough to pick "
    "extrapolating models.",
    "Report the upper tail of regret and the spread of selected degrees, not only medians. The "
    "differences between criteria are largest there.",
    "A conservative criterion such as the VC bound is a reasonable default when extrapolation is costly. "
    "Check it against a small amount of target-like data where possible, because it underfits when the "
    "relationship needs moderate complexity.",
])

h2("6.5. Limitations")
para("The synthetic functions, noise levels, and Gaussian mean shifts are our choices, and all shifts "
     "move the target toward larger inputs. The importance weights are exact, which is the best case for "
     "IWCV; with estimated weights its variance would likely be larger. The real-data cases use one "
     "predictor each, selected after inspecting diagnostics, with shifts constructed inside each pool. "
     "Label noise in real data compresses regret ratios toward 1. Only polynomial models were tested, and "
     "VC uses *h* = *d* + 1. Importance-weighted fitting and shift-aware information criteria [12, 14] "
     "were not tested. The paired intervals are unadjusted and the conditions are dependent, so the "
     "counts describe patterns rather than establish study-wide significance. BESTFIX is optimistic "
     "because it is chosen and evaluated on the same results.", indent=False)
para("Natural extensions are estimated density ratios, flattened weights *w*^{γ} with 0 < *γ* < 1 [12], "
     "variance-reduced IWCV [8], importance-weighted least squares, multivariate inputs, and other model "
     "families.")

# ------------------------------------------------------------------ 7 Conclusion
h1("7. Conclusion")
para("We compared AIC/BIC variants, VC penalization, CV, and IWCV for choosing polynomial degree under "
     "covariate shift with 20 to 80 training points, across four synthetic settings and three real-data "
     "case studies. The answer to the title question is not a single criterion:", indent=False)
bullets([
    "**IWCV does not reliably improve on CV at small sample sizes,** even with exact weights. It changed the median "
    "outcome in only 6 of 42 shifted conditions, in both directions, and made the upper tail heavier in "
    "32.",
    "**VC penalization was the most often preferred criterion,** but its advantage exists without shift "
    "and comes from a steep penalty that rarely selects extrapolating degrees. It loses when the "
    "relationship needs moderate complexity (Power Plant).",
    "**Shift raises regret for every criterion** and widens the gap to the best fixed degree, which "
    "itself varies from 1 to 5 across settings.",
])
para("Which criterion survives covariate shift depends less on how it treats the shift than on whether "
     "its built-in preference for simplicity matches the complexity the target region requires.")

# ------------------------------------------------------------------ reproducibility
runin("Reproducibility.",
      "All experiments use Python (NumPy, pandas, Matplotlib) with seed 0. The synthetic study is "
      "model_selection_experiment_v4.py and the real-data study is real_data_experiment.py. Per-condition "
      "CSV outputs (raw selections, summaries, paired intervals, effective sample sizes, fixed-degree "
      "tables) are saved with the code. The figures and tables in this report are generated from those "
      "files by make_figures.py and build_report.py.")

# ------------------------------------------------------------------ references
h1("References")
REFS = [
    "H. Akaike. A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6):716–723, 1974.",
    "T. Brooks, D. Pope, and M. Marcolini. Airfoil Self-Noise. UCI Machine Learning Repository, 1989.",
    "V. Cherkassky and Y. Ma. Comparison of model selection for regression. *Neural Computation*, 15(7):1691–1714, 2003.",
    "V. Cherkassky and F. Mulier. *Learning from Data: Concepts, Theory, and Methods*. 2nd ed. Wiley, 2007.",
    "V. Cherkassky, X. Shao, F. Mulier, and V. Vapnik. Model complexity control for regression using VC generalization bounds. *IEEE Transactions on Neural Networks*, 10(5):1075–1089, 1999.",
    "C. M. Hurvich and C.-L. Tsai. Regression and time series model selection in small samples. *Biometrika*, 76(2):297–307, 1989.",
    "L. Kish. *Survey Sampling*. Wiley, 1965.",
    "W. M. Kouw, J. H. Krijthe, and M. Loog. Robust importance-weighted cross-validation under sample selection bias. In *IEEE 29th International Workshop on Machine Learning for Signal Processing (MLSP)*, pages 1–6, 2019.",
    "W. M. Kouw and M. Loog. Effects of sampling skewness of the importance-weighted risk estimator on model selection. In *24th International Conference on Pattern Recognition (ICPR)*, pages 1468–1473, 2018.",
    "W. Nash, T. Sellers, S. Talbot, A. Cawthorn, and W. Ford. Abalone. UCI Machine Learning Repository, 1994.",
    "G. Schwarz. Estimating the dimension of a model. *The Annals of Statistics*, 6(2):461–464, 1978.",
    "H. Shimodaira. Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2):227–244, 2000.",
    "M. Sugiyama, M. Krauledat, and K.-R. Müller. Covariate shift adaptation by importance weighted cross validation. *Journal of Machine Learning Research*, 8:985–1005, 2007.",
    "M. Sugiyama and K.-R. Müller. Model selection under covariate shift. In *Artificial Neural Networks (ICANN 2005)*, LNCS 3697, pages 235–240. Springer, 2005.",
    "P. Tüfekci. Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods. *International Journal of Electrical Power & Energy Systems*, 60:126–140, 2014.",
    "P. Tüfekci and H. Kaya. Combined Cycle Power Plant. UCI Machine Learning Repository, 2014.",
    "V. N. Vapnik. *Statistical Learning Theory*. Wiley, 1998.",
]
for k, ref in enumerate(REFS, 1):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rr = p.add_run(f"[{k}] "); rr.font.size = Pt(8.5)
    add_runs(p, ref, size=8.5)

doc.core_properties.title = "Which Model-Selection Criterion Survives Covariate Shift?"
doc.core_properties.author = "Rackhel Fernando; Chen, Yung Yan; Chen, Kuan Chan"
doc.save(OUTFILE)
print("saved", OUTFILE)
