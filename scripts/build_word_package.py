"""Build complete Elsevier Neurocomputing Word (.docx) submission package."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

from word_content import REFS_DB, get_abstract, get_sections

PAPER_DIR = Path(r"c:\dev\ai-model\paper")
FIG_DIR = PAPER_DIR / "figures"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


class CiteRegistry:
    def __init__(self):
        self.order: list[str] = []
        self.map: dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        nums = []
        for k in keys:
            if k not in REFS_DB:
                raise KeyError(f"Unknown citation key: {k}")
            if k not in self.map:
                self.order.append(k)
                self.map[k] = len(self.order)
            nums.append(self.map[k])
        return "[" + ", ".join(str(n) for n in nums) + "]"


# ---------------------------------------------------------------------------
# Pure Structured OMML Builders (ZERO raw _, ^, {, } inside <m:t>)
# ---------------------------------------------------------------------------
def omml_run(text: str, italic: bool = True) -> OxmlElement:
    r = parse_xml(f'<m:r xmlns:m="{M_NS}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>')
    if not italic:
        r.append(parse_xml(f'<m:rPr xmlns:m="{M_NS}"><m:sty m:val="p"/></m:rPr>'))
    t = parse_xml(f'<m:t xmlns:m="{M_NS}" xml:space="preserve"></m:t>')
    t.text = text
    r.append(t)
    return r


def omml_sub(base_nodes, sub_nodes) -> OxmlElement:
    el = parse_xml(f'<m:sSub xmlns:m="{M_NS}"/>')
    e = parse_xml(f'<m:e xmlns:m="{M_NS}"/>')
    for n in (base_nodes if isinstance(base_nodes, list) else [omml_run(base_nodes)]):
        e.append(n)
    s = parse_xml(f'<m:sub xmlns:m="{M_NS}"/>')
    for n in (sub_nodes if isinstance(sub_nodes, list) else [omml_run(sub_nodes)]):
        s.append(n)
    el.append(e)
    el.append(s)
    return el


def omml_sup(base_nodes, sup_nodes) -> OxmlElement:
    el = parse_xml(f'<m:sSup xmlns:m="{M_NS}"/>')
    e = parse_xml(f'<m:e xmlns:m="{M_NS}"/>')
    for n in (base_nodes if isinstance(base_nodes, list) else [omml_run(base_nodes)]):
        e.append(n)
    s = parse_xml(f'<m:sup xmlns:m="{M_NS}"/>')
    for n in (sup_nodes if isinstance(sup_nodes, list) else [omml_run(sup_nodes)]):
        s.append(n)
    el.append(e)
    el.append(s)
    return el


def omml_subsup(base_nodes, sub_nodes, sup_nodes) -> OxmlElement:
    el = parse_xml(f'<m:sSubSup xmlns:m="{M_NS}"/>')
    e = parse_xml(f'<m:e xmlns:m="{M_NS}"/>')
    for n in (base_nodes if isinstance(base_nodes, list) else [omml_run(base_nodes)]):
        e.append(n)
    sb = parse_xml(f'<m:sub xmlns:m="{M_NS}"/>')
    for n in (sub_nodes if isinstance(sub_nodes, list) else [omml_run(sub_nodes)]):
        sb.append(n)
    sp = parse_xml(f'<m:sup xmlns:m="{M_NS}"/>')
    for n in (sup_nodes if isinstance(sup_nodes, list) else [omml_run(sup_nodes)]):
        sp.append(n)
    el.append(e)
    el.append(sb)
    el.append(sp)
    return el


def add_equation_para(doc: Document, elements: list, eq_num: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    omath_para = parse_xml(f'<m:oMathPara xmlns:m="{M_NS}"/>')
    omath = parse_xml(f'<m:oMath xmlns:m="{M_NS}"/>')
    for el in elements:
        omath.append(el)
    omath_para.append(omath)
    p._p.append(omath_para)
    run = p.add_run(f"    ({eq_num})")
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)


# ---------------------------------------------------------------------------
# Rich-Text Parser (real Word subscript/superscript/italic/bold/code)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|_\{[^}]+\}|\^\{[^}]+\})")


def add_rich_runs(p, text: str, font_size: float = 11.0):
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt(font_size - 1.5)
        elif tok.startswith("_{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            r.font.subscript = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
        elif tok.startswith("^{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            r.font.superscript = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)


def style_doc(doc: Document):
    sec = doc.sections[0]
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.54)
    sec.right_margin = Cm(2.54)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    fp._p.append(fldSimple)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.bold = True
    r.font.size = Pt(13 if level == 1 else 11.5)
    return p


def add_body(doc: Document, text: str, font_size: float = 11.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich_runs(p, text, font_size=font_size)
    return p


def add_three_line_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], note: str = ""):
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.bold = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))

    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'
        ))
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.1
        add_rich_runs(p, f"**{h}**", font_size=8.5)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.1
            add_rich_runs(p, val, font_size=8.5)

    if note:
        np = doc.add_paragraph()
        np.paragraph_format.space_before = Pt(2)
        np.paragraph_format.space_after = Pt(8)
        rn = np.add_run(note)
        rn.italic = True
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(9)


def add_figure(doc: Document, filename: str, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG_DIR / filename), width=Inches(6.0))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.space_after = Pt(10)
    add_rich_runs(cp, caption, font_size=9.5)
    for r in cp.runs:
        r.italic = True


def build_manuscript():
    doc = Document()
    style_doc(doc)
    c = CiteRegistry()
    sec = get_sections(c)

    # Title Page (Single-Anonymized, NO Acknowledgements)
    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(10)
    tr = tp.add_run("DendriTern: Three-Dimensional Metabolic Sparsity for Brain-Inspired Multimodal Foundation Models")
    tr.bold = True
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(15)

    ap = doc.add_paragraph()
    ap.paragraph_format.space_after = Pt(4)
    ar = ap.add_run("Kaan Sağtaşᵃ,*")
    ar.font.name = "Times New Roman"
    ar.font.size = Pt(11.5)

    afp = doc.add_paragraph()
    afp.paragraph_format.space_after = Pt(4)
    afr = afp.add_run("ᵃ Semruk Technology Inc., Sivas, Türkiye")
    afr.italic = True
    afr.font.name = "Times New Roman"
    afr.font.size = Pt(10.5)

    cp = doc.add_paragraph()
    cp.paragraph_format.space_after = Pt(12)
    cr = cp.add_run("* Corresponding author. E-mail address: kaansagtas@gmail.com (K. Sağtaş). ORCID: https://orcid.org/0000-0003-4689-7020")
    cr.font.name = "Times New Roman"
    cr.font.size = Pt(10)

    # Abstract & Keywords
    add_heading(doc, "Abstract", level=1)
    add_body(doc, get_abstract())

    kw_p = doc.add_paragraph()
    kw_p.paragraph_format.space_after = Pt(12)
    add_rich_runs(kw_p, "**Keywords:** Brain-inspired neural networks; Ternary quantization; Block-sparse computation; Multimodal learning; Adaptive computation depth; Hardware-algorithm co-design", font_size=10.5)

    # 1. Introduction
    add_heading(doc, "1. Introduction", level=1)
    for p in sec["1. Introduction"]:
        add_body(doc, p)

    # 2. Related Works
    add_heading(doc, "2. Related Works", level=1)
    for sub in [
        "2.1. Low-bit quantization and orthogonal rotation transforms",
        "2.2. Activation sparsity, spiking networks, and brain-inspired computing",
        "2.3. Adaptive computational depth, residual manifold stability, and early-exit dynamics",
        "2.4. Encoder-free multimodality, KV-cache compression, and conditional memory",
    ]:
        add_heading(doc, sub, level=2)
        for p in sec[sub]:
            add_body(doc, p)

    # 3. Materials and Method
    add_heading(doc, "3. Materials and Method", level=1)
    add_heading(doc, "3.1. Three-Dimensional Metabolic Factorization and encoder-free thalamic input", level=2)
    for p in sec["3.1. Three-Dimensional Metabolic Factorization and encoder-free thalamic input"]:
        add_body(doc, p)
    add_equation_para(doc, [
        omml_subsup("x", "t", "(0)"), omml_run(" = "),
        omml_sub([omml_run("Norm", italic=False)], [omml_sub("m", "t")]),
        omml_run("("), omml_sub("E", "tok"), omml_run("["), omml_sub("y", "t"),
        omml_run("] | "), omml_sub("W", "vis"), omml_run(" Unshuffle(Patch"),
        omml_sub("", "t"), omml_run(") + "), omml_sub("p", "t"), omml_run(")")
    ], "1")
    add_figure(doc, "Figure_1.png", "Figure 1. Overview of DendriTern's Three-Dimensional Metabolic Factorization: Encoder-Free Thalamic Input, CED Stem with Async Host-DDR5 Engram Prefetch, Canonical Ternary Core with Intra-Column H_{32} + Single-Pass mHC, and Surprise-Gated Cortical Loop.")

    add_heading(doc, "3.2. Spatial sparsity: lookahead cortical minicolumns and Intra-Column Hadamard", level=2)
    add_body(doc, sec["3.2. Spatial sparsity: lookahead cortical minicolumns and Intra-Column Hadamard"][0])
    add_equation_para(doc, [
        omml_sub("L", "lookahead"), omml_run(" = "), omml_sub("λ", "la"),
        omml_run(" ∑ "), omml_sub("D", "KL"),
        omml_run("(softmax("), omml_sub("s", "l"), omml_run(") || sg(softmax(||"),
        omml_subsup("z", "l", "dense"), omml_run("||"), omml_sub("", "2"), omml_run(")))")
    ], "2")
    add_body(doc, sec["3.2. Spatial sparsity: lookahead cortical minicolumns and Intra-Column Hadamard"][1])
    add_equation_para(doc, [
        omml_sub("z", "j"), omml_run(" = σ("), omml_sub("s", "l,j"),
        omml_run(") · min(ReLU("), omml_sub("W", "up,j"), omml_run(" "), omml_sub("x", "l"),
        omml_run(")"), omml_sup("", "2"), omml_run(", 10.0), ∀ "), omml_run("j"),
        omml_run(" ∈ "), omml_sub("S", "l"), omml_run(";   "), omml_sub("z", "j"),
        omml_run(" = 0, ∀ "), omml_run("j"), omml_run(" ∉ "), omml_sub("S", "l")
    ], "3")
    add_body(doc, sec["3.2. Spatial sparsity: lookahead cortical minicolumns and Intra-Column Hadamard"][2])
    add_body(doc, sec["3.2. Spatial sparsity: lookahead cortical minicolumns and Intra-Column Hadamard"][3])

    add_heading(doc, "3.3. Temporal sparsity: Single-Pass mHC and CED surprise-gated cortical loop", level=2)
    add_body(doc, sec["3.3. Temporal sparsity: Single-Pass mHC and CED surprise-gated cortical loop"][0])
    add_equation_para(doc, [
        omml_sub("X", "l+1"), omml_run(" = "), omml_subsup("H", "l", "res"),
        omml_sub("X", "l"), omml_run(" + "), omml_sub("β", "l"), omml_run(" · "),
        omml_sub("F", "l"), omml_run("("), omml_subsup("α", "l", "T"),
        omml_sub("X", "l"), omml_run(")"), omml_sup("", "T")
    ], "4")
    add_equation_para(doc, [
        omml_subsup("p", "halt", "(r)"), omml_run(" = σ("), omml_sub("W", "halt"),
        omml_run(" [RMSNorm("), omml_sub("h", "r"), omml_run(") || RMSNorm("),
        omml_sub("h", "r"), omml_run(" − "), omml_sub("h", "r−1"),
        omml_run(")] − 2("), omml_run("b"), omml_run(" − 0.5)),   "),
        omml_sub("L", "ponder"), omml_run(" = "), omml_sub("λ", "p"),
        omml_run(" (E["), omml_run("r"), omml_run("] − "), omml_sub("r", "target"),
        omml_run(")"), omml_sup("", "2")
    ], "5")

    add_heading(doc, "3.4. Memory-compute factorization: 3:1 SWA/INT4 global attention and host-DDR5 Engram", level=2)
    add_body(doc, sec["3.4. Memory-compute factorization: 3:1 SWA/INT4 global attention and host-DDR5 Engram"][0])
    add_equation_para(doc, [
        omml_sub("h", "2,m"), omml_run("("), omml_run("t"), omml_run(") = ("),
        omml_sub("p", "1,m"), omml_sub("y", "t"), omml_run(" + "),
        omml_sub("p", "2,m"), omml_sub("y", "t−1"), omml_run(") mod "), omml_run("P"),
        omml_run(",   "), omml_sub("h", "3,m"), omml_run("("), omml_run("t"), omml_run(") = ("),
        omml_sub("p", "1,m"), omml_sub("y", "t"), omml_run(" + "),
        omml_sub("p", "2,m"), omml_sub("y", "t−1"), omml_run(" + 97"),
        omml_sub("y", "t−2"), omml_run(") mod "), omml_run("P")
    ], "6")

    add_heading(doc, "3.5. Hardware-algorithm co-design with custom Triton GPU kernels", level=2)
    add_body(doc, sec["3.5. Hardware-algorithm co-design with custom Triton GPU kernels"][0])

    add_heading(doc, "3.6. Datasets, training protocol, and NVML energy benchmark setup", level=2)
    add_body(doc, sec["3.6. Datasets, training protocol, and NVML energy benchmark setup"][0])

    # 4. Results (Strict sequential Figure 2 -> 3 -> 4 -> 5 -> 6 and Table 1 -> 2 -> 3 -> 4)
    add_heading(doc, "4. Results", level=1)
    add_heading(doc, "4.1. Controlled Stage 0 to 3 multimodal ablation and iso-active-FLOP baseline", level=2)
    add_body(doc, sec["4.1. Controlled Stage 0 to 3 multimodal ablation and iso-active-FLOP baseline"][0])
    add_three_line_table(
        doc,
        "Table 1. Controlled Stage 0 → 3 multimodal ablation ladder + iso-active-FLOP dense baseline (5,000 steps).",
        ["Stage / Variant", "GPU Tot (M)", "Active (M)", "DDR5 (M)", "Wt VRAM (MB)", "MFLOPs/tok", "Text PPL", "Best MM PPL", "Final MM PPL", "MM Top-1 (%)", "*r̄*", "Dead (%)"],
        [
            ["Stage 0: Dense BF16", "77.68", "50.33", "0.0", "148.17", "100.66", "223.94", "12.47", "26.79", "59.14", "1.00", "0.0"],
            ["Stage 0-IsoFLOP (3L)", "39.92", "12.58", "0.0", "76.15", "25.17", "306.19", "13.40", "26.81", "57.81", "1.00", "0.0"],
            ["Stage 1: +Spatial Ternary", "66.18", "18.87", "0.0", "64.36", "37.75", "414.40", "13.70", "13.70", "56.98", "1.00", "0.0"],
            ["Stage 2: +Temporal Loop", "46.76", "12.58", "0.0", "58.26", "25.17", "514.05", "15.85", "15.85", "56.50", "2.23", "0.0"],
            ["Stage 3: +DDR5 Engram", "46.50", "12.58", "256.0", "58.62", "25.17", "512.62", "15.48", "15.73", "56.44", "2.09", "0.0"],
        ],
        "Note: Text Top-1 accuracies are 26.66%, 23.71%, 20.85%, 19.68%, and 19.65% for Stages 0, 0-IsoFLOP, 1, 2, and 3, respectively."
    )
    add_figure(doc, "Figure_2.png", "Figure 2. Stage 0 → 3 and Stage 0-IsoFLOP validation perplexity on (a) Text+GSM8K and (b) Multimodal ChartQA.")

    add_heading(doc, "4.2. Three-seed micro-ablations and verification of the Hadamard-Sparsity Paradox", level=2)
    add_body(doc, sec["4.2. Three-seed micro-ablations and verification of the Hadamard-Sparsity Paradox"][0])
    add_three_line_table(
        doc,
        "Table 2. 3-seed micro-ablation verification (1,500 steps, seeds {101, 202, 303}, mean ± std).",
        ["Micro-Ablation Variant", "Combined PPL", "Mean Energy (kJ)", "Avg Loop *r̄*"],
        [
            ["Global Hadamard (Stage 1)", "429.00 ± 6.91", "291.3", "1.00"],
            ["Intra-Column *H*_{32} (Stage 1, Ours)", "424.55 ± 9.48", "241.3", "1.00"],
            ["Naive Early-Exit (Stage 2)", "492.71 ± 4.31", "240.8", "2.55"],
            ["CED Surprise Loop (Stage 2, Ours)", "489.68 ± 8.88", "237.0", "2.46"],
            ["Stage 0 Dense (3-seed)", "208.68 ± 1.09", "96.1", "1.00"],
            ["Stage 3 Full DendriTern (3-seed)", "506.69 ± 15.53", "243.6", "2.44"],
        ]
    )
    add_figure(doc, "Figure_3.png", "Figure 3. Empirical verification of the Hadamard-Sparsity Paradox: Intra-Column H_{32} preserves 75.9% block sparsity while reducing INT4 quantization MSE by 3.78×.")

    add_heading(doc, "4.3. 1B-7B FFN decode kernel scaling, NVML energy, and auxiliary systems benchmarks", level=2)
    add_body(doc, sec["4.3. 1B-7B FFN decode kernel scaling, NVML energy, and auxiliary systems benchmarks"][0])
    add_three_line_table(
        doc,
        "Table 3. 1B–7B FFN up-projection decode kernel scaling on RTX 4080 SUPER (5-trial mean ± std, 1.5 s NVML windows).",
        ["Scale", "Method", "Decode (tok/s)", "Avg Power (W)", "Energy (J/tok)", "Wt VRAM (GB)"],
        [
            ["1B", "Dense-FP16", "1208.4 ± 36.0", "236.5", "0.1946 ± 0.0373", "0.500"],
            ["1B", "Dense-Ternary", "948.8 ± 0.1", "248.5", "0.2619 ± 0.0026", "0.070"],
            ["1B", "Unstructured-CSR-75% (FP32)", "887.9 ± 0.1", "227.0", "0.2557 ± 0.0054", "0.500"],
            ["1B", "DendriTern (Ours)", "3254.4 ± 9.2", "225.9", "0.0694 ± 0.0003", "0.070"],
            ["3B", "Dense-FP16", "558.6 ± 0.1", "254.0", "0.4547 ± 0.0116", "1.125"],
            ["3B", "Dense-Ternary", "427.7 ± 0.1", "248.6", "0.5814 ± 0.0045", "0.158"],
            ["3B", "Unstructured-CSR-75% (FP32)", "389.3 ± 0.0", "229.1", "0.5885 ± 0.0113", "1.125"],
            ["3B", "DendriTern (Ours)", "1510.0 ± 0.2", "229.0", "0.1516 ± 0.0005", "0.158"],
            ["7B", "Dense-FP16", "237.7 ± 0.0", "254.1", "1.0691 ± 0.0228", "2.688"],
            ["7B", "Dense-Ternary", "182.1 ± 0.0", "251.0", "1.3779 ± 0.0066", "0.378"],
            ["7B", "Unstructured-CSR-75% (FP32)", "161.5 ± 0.0", "234.5", "1.4520 ± 0.0211", "2.687"],
            ["7B", "DendriTern (Ours)", "675.0 ± 0.2", "240.3", "0.3561 ± 0.0028", "0.378"],
        ]
    )
    add_three_line_table(
        doc,
        "Table 4. Auxiliary systems, memory, and end-to-end PyTorch-eager benchmarks on RTX 4080 SUPER.",
        ["System Component / Benchmark", "Baseline", "DendriTern (Ours)"],
        [
            ["Single-Pass mHC Mixing (*B*=16, *T*=256)", "0.339 ± 0.072 ms (PyTorch)", "0.112 ± 0.001 ms (3.02×)"],
            ["Host-DDR5 Engram (256M, 0 MB VRAM)", "1.409 ± 0.145 ms (Sync)", "1.263 ± 0.167 ms (Async)"],
            ["Real 4K-Context Peak VRAM (~75M)", "0.867 GB (Stage 0)", "0.760 GB (−12.3%)"],
            ["7B KV-Cache @ 16K Context", "524.3 KB/tok", "21.5 KB/tok (24.38×)"],
            ["End-to-End PyTorch-Eager (~75M, un-fused)", "314,309 ± 655 tok/s", "64,073 ± 774 tok/s"],
        ]
    )
    add_figure(doc, "Figure_4.png", "Figure 4. 1B–7B FFN decode kernel throughput and real 100 Hz NVML energy per token on RTX 4080 SUPER.")

    add_heading(doc, "4.4. Emergent multimodal specialization and continuous effort knob", level=2)
    add_body(doc, sec["4.4. Emergent multimodal specialization and continuous effort knob"][0])
    add_figure(doc, "Figure_5.png", "Figure 5. Top: Per-patch surprise loop depth (r ∈ {1, ..., 4}) on held-out ChartQA images. Bottom: Emergent 8× visual minicolumn specialization vs. uniform text firing.")
    add_figure(doc, "Figure_6.png", "Figure 6. Continuous effort knob b ∈ [0, 1] trade-off between average loop depth r̄ and validation perplexity.")

    # 5. Discussion
    add_heading(doc, "5. Discussion", level=1)
    add_heading(doc, "5.1. Resolving the Hadamard-Sparsity Paradox relative to rotated low-bit LLMs", level=2)
    for p in sec["5.1. Resolving the Hadamard-Sparsity Paradox relative to rotated low-bit LLMs"]:
        add_body(doc, p)

    add_three_line_table(
        doc,
        "Table 5. Architectural positioning of DendriTern against contemporary low-bit, sparse, adaptive-depth, and KV-compressed models.",
        ["Architecture / Method", "Weight Precision", "Block-Zero Sparsity", "Adaptive Depth & KV Continuity", "Memory Offloading", "Multimodal Ingestion"],
        [
            [f"BitNet v2 {c.cite('wang2025bitnetv2')}", "1.58-bit ternary", "0% (Global *H*)", "Fixed depth", "None", "Text-only"],
            [f"QuaRot / SpinQuant {c.cite('ashkboos2024quarot', 'liu2024spinquant')}", "4-bit PTQ", "0% (Global *H*)", "Fixed depth", "None", "Text-only"],
            [f"LaRoSA {c.cite('liu2025larosa')}", "FP16", "40% rotated Top-*K*", "Fixed depth", "None", "Text-only"],
            [f"MoR {c.cite('bae2025mor')}", "BF16", "Dense FFN", "Token recursion + KV share", "None", "Text-only"],
            [f"Shared Attention {c.cite('neuro_shared_attn')}", "FP16", "Dense FFN", "Fixed depth (shared attn)", "None", "Text-only"],
            [f"HCAttention {c.cite('neuro_hcattention')}", "FP16", "Dense FFN", "Fixed depth (eviction)", "CPU value offload", "Text-only"],
            [f"STCSNN / MK-SGN {c.cite('neuro_stcsnn', 'neuro_mksgn')}", "Spike-train", "Event-driven", "Temporal spike steps", "None", "Vision / Skeleton"],
            [f"Gemma 4 12B {c.cite('gemma2026gemma4')}", "BF16 / Q4", "Dense FFN", "Fixed depth (5:1 SWA)", "None", "Encoder-free (35M)"],
            [f"DeepSeek-V4.1-Flash {c.cite('deepseek2026v41')}", "FP8 / MoE", "MoE routing", "CED prefill/decode", "Host-RAM Engram", "Multimodal"],
            ["DendriTern (Ours)", "2-bit ternary", "75.9% (*I*_{M} ⊗ *H*_{32})", "CED + Surprise Loop", "256M DDR5 Engram", "Encoder-free (64 tok)"],
        ]
    )

    for sub in [
        "5.2. Breaking the Memory Wall: why lookahead sparsity-ternary co-design beats dense ternary and unstructured CSR",
        "5.3. Adaptive temporal depth, Birkhoff manifold stability, and overcoming early-exit KV corruption",
        "5.4. Heterogeneous memory-compute factorization compared with recent KV compression frameworks",
        "5.5. Bridging biological plausibility, spiking neural networks, and encoder-free multimodal generalization",
        "5.6. Limitations, threats to validity, and future research directions",
    ]:
        add_heading(doc, sub, level=2)
        for p in sec[sub]:
            add_body(doc, p)

    # 6. Conclusion
    add_heading(doc, "6. Conclusion", level=1)
    for p in sec["6. Conclusion"]:
        add_body(doc, p)

    # Appendices
    add_heading(doc, "Appendix A. Hyperparameters and Optimization", level=1)
    add_three_line_table(
        doc,
        "Table A.1. Complete hyperparameter configuration for DendriTern Stage 0 → 3.",
        ["Parameter", "Value", "Parameter", "Value"],
        [
            ["*d*_{model} / *n*_{heads}", "512 / 8", "*d*_{ff} / *c* / *M* / *k*", "2048 / 32 / 64 / 16"],
            ["Ternary group *g* / Act bits", "128 / 4-bit STE", "mHC streams *n* / Sinkhorn", "4 / 4 iters (fp32)"],
            ["CED stem / core / *R*_{max}", "4 / 2 / 4", "*r*_{target} / *λ*_{p} / *λ*_{la}", "2.0 / 0.02 / 0.01"],
            ["SWA window *n*_{win} / ratio", "128 / 3:1", "Engram *P* / *H*_{e} / *d*_{e}", "1,000,003 / 4 / 256"],
            ["Muon LR / AdamW LR / Warmup", "5×10^{−3} / 5×10^{−4} / 5%", "Image size / patch / tokens", "256² / 16² (2×2) / 64"],
        ]
    )

    add_heading(doc, "Appendix B. Triton Block-Sparse Ternary GEMV Algorithm", level=1)
    add_body(
        doc,
        "**Algorithm B.1** (`triton_blocksparse_ternary_gemv`): Given input *x* ∈ ℝ^{K}, packed weights *W*_{pack} ∈ `int32`^{M × c × K/16}, scales *γ*, and lookahead active indices *S*_{l} ∈ ℤ^{k}: "
        "(1) Map thread block (*p*_{c}, *p*_{r}) ∈ {0, ..., *k* − 1} × {0, ..., *c* − 1} to active minicolumn *j* = *S*_{l}[*p*_{c}]; "
        "(2) Initialize accumulator *acc* ← 0.0; "
        "(3) For *k*_{0} = 0, *g*, 2*g*, ..., *K* − *g*: load *x*_{blk} ← *x*[*k*_{0} : *k*_{0} + *g*] and *w*_{int32} ← *W*_{pack}[*j*, *p*_{r}, *k*_{0}/16 : (*k*_{0}+*g*)/16], unpack 16 ternary values per `int32` in registers via *w* ← ((*w*_{int32} >> [0, 2, ..., 30]) & 3) − 1, and accumulate *acc* ← *acc* + *γ*[*j*, *p*_{r}, *k*_{0}/*g*] · sum(*x*_{blk} ⊙ *w*); "
        "(4) Store *y*[*p*_{c} · *c* + *p*_{r}] ← *acc*."
    )

    # Mandatory Neurocomputing End-Matter
    add_heading(doc, "CRediT authorship contribution statement", level=1)
    add_body(doc, "Kaan Sağtaş: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Resources, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration.")

    add_heading(doc, "Declaration of competing interest", level=1)
    add_body(doc, "The author declares that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.")

    add_heading(doc, "Funding", level=1)
    add_body(doc, "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.")

    add_heading(doc, "Data availability", level=1)
    add_body(doc, "The FineWeb-Edu, GSM8K, and ChartQA datasets used in this study are publicly available on Hugging Face. The complete DendriTern implementation, custom Triton kernels, NVML benchmark scripts, 3-seed ablation runners, and figure generation scripts will be made publicly available at [Repository URL] upon publication and are available from the corresponding author upon request.")

    add_heading(doc, "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", level=1)
    add_body(doc, "During the preparation of this work the author used large language model coding and writing assistants to improve readability, structure the manuscript, and assist with software engineering and Triton kernel prototyping. All model training runs, NVML hardware energy measurements, statistical analyses, and programmatic Matplotlib visualizations were executed deterministically on local workstation hardware from raw experimental logs without AI-generated or AI-altered research imagery. After using these tools, the author reviewed, verified, and edited the content and code as needed and takes full responsibility for the content of the published article.")

    add_heading(doc, "Acknowledgements", level=1)
    add_body(doc, "The author thanks the open-source PyTorch, Triton, and Hugging Face communities for providing the foundational software infrastructure used in this work.")

    add_heading(doc, "References", level=1)
    for idx, key in enumerate(c.order, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(f"[{idx}] {REFS_DB[key]}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)

    out_path = PAPER_DIR / "DendriTern_Neurocomputing_Manuscript.docx"
    doc.save(str(out_path))
    print("Saved:", out_path)


def build_highlights():
    doc = Document()
    style_doc(doc)
    add_heading(doc, "Highlights", level=1)
    bullets = [
        "Intra-column Hadamard preserves 75.9% block zeros and cuts 4-bit MSE by 3.78x.",
        "Custom 2-bit block-sparse Triton FFN kernel cuts 7B decode energy by 3.00x.",
        "Causal encoder stem + surprise loop avoids early-exit KV-cache corruption.",
        "3:1 SWA and INT4 global attention cut 16K-context KV cache by 24.38x.",
        "256M host-DDR5 Engram offloads static memory at 0 MB GPU VRAM via async prefetch.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Highlight too long ({len(b)}): {b}"
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(b)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
    out = PAPER_DIR / "DendriTern_Highlights.docx"
    doc.save(str(out))
    print("Saved:", out)


def build_vitae():
    doc = Document()
    style_doc(doc)
    add_heading(doc, "Author Biography (Vitae)", level=1)
    bio = (
        "Kaan Sağtaş graduated from the Faculty of Dentistry at Sivas Cumhuriyet University in 2017. "
        "He is currently a fourth-year undergraduate student in the Department of Industrial Engineering "
        "at Sivas Cumhuriyet University (enrolled in 2022, expected graduation 2027). For the past five years, "
        "he has been conducting artificial intelligence research and development at Semruk Technology Inc. "
        "in Sivas, Türkiye (ORCID: 0000-0003-4689-7020). His research interests include brain-inspired neural "
        "architectures, low-bit ternary quantization, block-sparse GPU computing, and energy-efficient multimodal foundation models."
    )
    add_body(doc, bio)
    out = PAPER_DIR / "DendriTern_Vitae.docx"
    doc.save(str(out))
    print("Saved:", out)


def build_cover_letter():
    doc = Document()
    style_doc(doc)
    lines = [
        "Prof. Zidong Wang",
        "Managing Editor-in-Chief",
        "Neurocomputing (Elsevier)",
        "",
        "Subject: Submission of Regular Article — \"DendriTern: Three-Dimensional Metabolic Sparsity for Brain-Inspired Multimodal Foundation Models\"",
        "",
        "Dear Prof. Wang,",
        "",
        "Please find enclosed our manuscript entitled \"DendriTern: Three-Dimensional Metabolic Sparsity for Brain-Inspired Multimodal Foundation Models\" for consideration as a Regular Article in Neurocomputing.",
        "",
        "This work aligns directly with Neurocomputing's core scope in neural network architectures, learning methods, network dynamics, biological neural network modelling, and hardware-software neurocomputing co-design. Rather than combining existing modules, we identify and resolve two fundamental theoretical and systems failures that emerge when unifying ternary Hadamard quantization, block-sparse activation, and adaptive recursion: (1) the Hadamard-Sparsity Paradox, resolved mathematically (Theorem 1) and empirically via Intra-Column Block-Diagonal Walsh-Hadamard Rotation (*I*_{M} ⊗ *H*_{32}), preserving 75.9% exact block zeros while cutting 4-bit quantization MSE by 3.78x; and (2) Early-Exit KV Corruption, resolved via a Causal Encoder-Decoder (CED) stem with single-shot global KV projection feeding a surprise-gated canonical ternary core.",
        "",
        "On an NVIDIA RTX 4080 SUPER, our custom 2-bit packed block-sparse Triton FFN decode kernel achieves 2.84x higher throughput (675.0 vs. 237.7 tok/s) and 3.00x lower NVML-measured energy per token (0.356 vs. 1.069 J/tok) at 7B dimensions, while controlled ~75M-scale multimodal ablations (including an iso-active-FLOP dense baseline and 3-seed confidence intervals) demonstrate complete resistance to ChartQA overfitting and emergent 8x visual minicolumn specialization.",
        "",
        "I confirm that this manuscript is original, has not been published previously, has not been posted on any preprint server, and is not under consideration for publication elsewhere. There are no competing financial or personal interests to declare.",
        "",
        "Thank you for your time and consideration.",
        "",
        "Sincerely,",
        "Kaan Sağtaş",
        "Semruk Technology Inc., Sivas, Türkiye",
        "Email: kaansagtas@gmail.com | ORCID: https://orcid.org/0000-0003-4689-7020",
    ]
    for ln in lines:
        add_body(doc, ln)
    out = PAPER_DIR / "DendriTern_Cover_Letter.docx"
    doc.save(str(out))
    print("Saved:", out)


if __name__ == "__main__":
    build_manuscript()
    build_highlights()
    build_vitae()
    build_cover_letter()
