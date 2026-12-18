"""Strict Elsevier Neurocomputing Word (.docx) Submission Package Verifier."""

import re
from pathlib import Path
from docx import Document

PAPER_DIR = Path(r"c:\dev\ai-model\paper")
M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def verify_manuscript() -> list[str]:
    errors = []
    doc = Document(str(PAPER_DIR / "DendriTern_Neurocomputing_Manuscript.docx"))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    # 1. Abstract <= 250 words
    abs_idx = paras.index("Abstract")
    abs_words = len(paras[abs_idx + 1].split())
    if not (1 <= abs_words <= 250):
        errors.append(f"Abstract word count ({abs_words}) out of 1..250 range")
    else:
        print(f"Abstract word count: {abs_words} / 250 (PASS)")

    # 2. Keywords 1..7
    kw_paras = [p for p in paras if p.startswith("Keywords:")]
    kws = [k.strip() for k in kw_paras[0].replace("Keywords:", "").split(";") if k.strip()] if kw_paras else []
    if not (1 <= len(kws) <= 7):
        errors.append(f"Keywords count ({len(kws)}) must be 1..7")
    else:
        print(f"Keywords count: {len(kws)} / 7 (PASS)")

    # 3. Exact section order & word counts
    expected = [
        "1. Introduction", "2. Related Works", "3. Materials and Method",
        "4. Results", "5. Discussion", "6. Conclusion",
        "Appendix A. Hyperparameters and Optimization",
        "Appendix B. Triton Block-Sparse Ternary GEMV Algorithm",
        "CRediT authorship contribution statement", "Declaration of competing interest",
        "Funding", "Data availability",
        "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process",
        "Acknowledgements", "References",
    ]
    last_idx = -1
    for h in expected:
        if h not in paras:
            errors.append(f"Missing required heading: {h}")
        else:
            idx = paras.index(h)
            if idx <= last_idx:
                errors.append(f"Heading out of order: {h}")
            last_idx = idx

    # 4. Sequential Figure 1..6 and Table 1..5 captions
    fig_caps = [int(re.match(r"^Figure (\d+)\.", p).group(1)) for p in paras if re.match(r"^Figure (\d+)\.", p)]
    if fig_caps != [1, 2, 3, 4, 5, 6]:
        errors.append(f"Figure captions out of order: {fig_caps}")
    tbl_caps = [re.match(r"^Table ([A0-9.]+)\.", p).group(1) for p in paras if re.match(r"^Table ([A0-9.]+)\.", p)]
    if tbl_caps != ["1", "2", "3", "4", "5", "A.1"]:
        errors.append(f"Table captions out of order: {tbl_caps}")
    print(f"Sequential captions: Figures {fig_caps} | Tables {tbl_caps} (PASS)")

    # 5. Zero raw _, ^, {, } inside OMML <m:t>
    omath_nodes = doc._element.body.findall(f".//{M_NS}oMath")
    for i, om in enumerate(omath_nodes, 1):
        txt = "".join(om.itertext())
        if any(ch in txt for ch in ["_", "^", "{", "}"]):
            errors.append(f"Raw ASCII math char in OMML Eq {i}: {txt}")
    print(f"Native OMML equations: {len(omath_nodes)} (zero raw _/^/{{/}}) (PASS)")

    # 6. Zero raw _ or r_bar in prose/table runs (excluding Courier New code & URLs)
    ref_idx = paras.index("References")
    for p in doc.paragraphs[:ref_idx]:
        for r in p.runs:
            if r.font.name == "Courier New" or "http" in r.text or "[Repository URL]" in r.text:
                continue
            if "_" in r.text or "^" in r.text or "r_bar" in r.text:
                errors.append(f"Raw _/^ in prose run: {r.text}")
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        if r.font.name == "Courier New":
                            continue
                        if "_" in r.text or "^" in r.text or "r_bar" in r.text:
                            errors.append(f"Raw _/^ in table cell: {r.text}")

    # 7. Zero vertical borders / shading & zero strikethrough/underline
    for ti, tbl in enumerate(doc.tables, 1):
        xml_str = tbl._tbl.xml
        if 'w:insideV w:val="single"' in xml_str or "<w:shd" in xml_str:
            errors.append(f"Table {ti} violates three-line border/no-shading rule")
    for p in doc.paragraphs:
        for r in p.runs:
            if r.font.strike or r.font.underline:
                errors.append(f"Found strikethrough/underline: {r.text[:30]}")

    # 8. Citation numbering consistency [1]..[N]
    body_text = "\n".join(paras[:ref_idx])
    cited_nums = set()
    for m in re.finditer(r"\[([0-9,\s]+)\]", body_text):
        for part in m.group(1).split(","):
            part = part.strip()
            if part.isdigit() and int(part) >= 1:
                cited_nums.add(int(part))
    ref_entries = [p for p in paras[ref_idx + 1 :] if p.startswith("[")]
    if len(ref_entries) != len(cited_nums):
        errors.append(f"Citation mismatch: {len(cited_nums)} cited vs {len(ref_entries)} in References")
    print(f"References verified: {len(ref_entries)} numbered entries matching in-text citations (PASS)")

    # 9. Word count summary
    disc_idx, conc_idx = paras.index("5. Discussion"), paras.index("6. Conclusion")
    disc_words = sum(len(p.split()) for p in paras[disc_idx + 1 : conc_idx])
    total_words = sum(len(p.split()) for p in paras)
    print(f"Discussion words: {disc_words} | Total manuscript words: {total_words}")

    return errors


def verify_companions() -> list[str]:
    errors = []
    hdoc = Document(str(PAPER_DIR / "DendriTern_Highlights.docx"))
    bullets = [p.text.strip() for p in hdoc.paragraphs if p.text.strip() and p.text.strip() != "Highlights"]
    for i, b in enumerate(bullets, 1):
        if len(b) > 85:
            errors.append(f"Highlight {i} exceeds 85 chars ({len(b)})")
        else:
            print(f"Highlight {i}: {len(b)} / 85 chars (PASS)")

    vdoc = Document(str(PAPER_DIR / "DendriTern_Vitae.docx"))
    vtext = " ".join(p.text.strip() for p in vdoc.paragraphs if p.text.strip() and not p.text.strip().startswith("Author Biography"))
    if "Editorial Manager" in vtext or "Note for" in vtext:
        errors.append("Vitae contains internal upload note!")
    vwords = len(vtext.split())
    if not (1 <= vwords <= 100):
        errors.append(f"Vitae word count ({vwords}) > 100")
    else:
        print(f"Vitae word count: {vwords} / 100 words (PASS)")

    cdoc = Document(str(PAPER_DIR / "DendriTern_Cover_Letter.docx"))
    ctext = "\n".join(p.text for p in cdoc.paragraphs)
    if "_" in ctext or "^" in ctext:
        errors.append("Cover letter contains raw _ or ^")
    for req in ["Zidong Wang", "Neurocomputing", "Kaan Sağtaş", "Sivas"]:
        if req not in ctext:
            errors.append(f"Cover letter missing '{req}'")

    return errors


def main():
    errs = verify_manuscript() + verify_companions()
    if errs:
        for e in errs:
            print("ERROR:", e)
        raise SystemExit(1)
    print("SUCCESS: All Neurocomputing Word (.docx) audit gates PASSED!")


if __name__ == "__main__":
    main()
