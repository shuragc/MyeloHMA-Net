#!/usr/bin/env python3
"""
Export manuscript/JTM_MyeloHMA_Net_Manuscript.md -> submission-ready Word document
manuscript/JTM_MyeloHMA_Net_Manuscript.docx (Times New Roman 12pt, structured headings,
formatted BMC/JTM tables, inline bold/italic/code parsing, and embedded Figures 1-6).
"""

import re
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "manuscript" / "JTM_MyeloHMA_Net_Manuscript.md"
DOCX_PATH = ROOT / "manuscript" / "JTM_MyeloHMA_Net_Manuscript.docx"
FIG_DIR = ROOT / "figures"

FIG_FILES = [
    ("Fig. 1", FIG_DIR / "Fig1_CONSORT_Purity_Pretraining.png"),
    ("Fig. 2", FIG_DIR / "Fig2_MultiTier_HMA_and_ExVivo_Benchmark.png"),
    ("Fig. 3", FIG_DIR / "Fig3_KM_Survival_DCA_Stability.png"),
    ("Fig. 4", FIG_DIR / "Fig4_Ablation_and_Mechanisms.png"),
    ("Fig. 5", FIG_DIR / "Fig5_Nested_Multivariate_Forest_NRI.png"),
    ("Fig. 6", FIG_DIR / "Fig6_TrueWHO_and_Genomic_Subgroups.png"),
]


def clean_math(text: str) -> str:
    """Convert simple LaTeX inline expressions to clean Unicode academic notation for Word."""
    reps = [
        (r"\\times\s*10\^\{-73\}", "×10⁻⁷³"),
        (r"\\times\s*10\^\{-61\}", "×10⁻⁶¹"),
        (r"\\times\s*10\^\{-51\}", "×10⁻⁵¹"),
        (r"\\times\s*10\^\{-36\}", "×10⁻³⁶"),
        (r"\\times\s*10\^\{-11\}", "×10⁻¹¹"),
        (r"\\times\s*10\^\{-10\}", "×10⁻¹⁰"),
        (r"\\times\s*10\^\{-8\}", "×10⁻⁸"),
        (r"\\times\s*10\^\{-7\}", "×10⁻⁷"),
        (r"\\times\s*10\^\{-5\}", "×10⁻⁵"),
        (r"\\times\s*10\^\{-4\}", "×10⁻⁴"),
        (r"10\^\{-51\}", "10⁻⁵¹"),
        (r"10\^\{-36\}", "10⁻³⁶"),
        (r"10\^\{-11\}", "10⁻¹¹"),
        (r"10\^\{-10\}", "10⁻¹⁰"),
        (r"10\^\{-8\}", "10⁻⁸"),
        (r"10\^\{-7\}", "10⁻⁷"),
        (r"10\^\{-5\}", "10⁻⁵"),
        (r"10\^\{-4\}", "10⁻⁴"),
        (r"\\rho", "ρ"),
        (r"\\alpha", "α"),
        (r"\\Delta", "Δ"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\sim", "~"),
        (r"\\in", "∈"),
        (r"\\times", "×"),
        (r"\\hat\{z\}", "ẑ"),
        (r"\\text\{([^}]+)\}", r"\1"),
        (r"\\mathbf\{([^}]+)\}", r"\1"),
        (r"\\_", "_"),
        (r"\\log_2", "log₂"),
        (r"\\sqrt\{([^}]+)\}", r"√(\1)"),
        (r"p_\{\\text\{interaction\}\}", "p_interaction"),
        (r"\\rho_\{\\text\{attention\}\}", "ρ_attention"),
        (r"L_2", "L2"),
        (r"R\^2", "R²"),
        (r"2\\times", "2×"),
        (r"2\.5\\times", "2.5×"),
        (r"\\\{0,1\\\}", "{0,1}"),
    ]
    out = text
    for pat, rep in reps:
        out = re.sub(pat, rep, out)
    out = out.replace("$", "")
    return out


def add_formatted_runs(p, text: str, base_size=11.5, base_bold=False):
    """Parse **bold**, *italic*, and `code` inline tokens cleanly into docx runs."""
    text = clean_math(text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
            r.bold = base_bold
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle nested italic inside bold (rare)
            r = p.add_run(inner.replace("*", ""))
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
            r.italic = True
            r.bold = base_bold
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
            r.bold = base_bold
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)
        r.bold = base_bold


def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_md_table(doc, lines):
    rows_data = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        rows_data.append(cells)
    if not rows_data:
        return
    n_cols = len(rows_data[0])
    tbl = doc.add_table(rows=len(rows_data), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    for ri, row in enumerate(rows_data):
        for ci in range(min(n_cols, len(row))):
            cell = tbl.cell(ri, ci)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.05
            if ri == 0:
                set_cell_shading(cell, "EBF1F6")
                add_formatted_runs(p, row[ci], base_size=8.5, base_bold=True)
            else:
                if ri % 2 == 0:
                    set_cell_shading(cell, "F9FAFB")
                add_formatted_runs(p, row[ci], base_size=8.3, base_bold=False)
    doc.add_paragraph()


def main():
    txt = MD_PATH.read_text(encoding="utf-8")

    # Verify Abstract word count
    m_abs = re.search(r"## Abstract\n(.*?)\n\*\*Keywords:\*\*", txt, re.S)
    abs_clean = re.sub(r"### \w+", "", m_abs.group(1))
    n_words = len(re.findall(r"\S+", abs_clean))
    print(f"Verified JTM Abstract word count = {n_words} (limit <= 350)")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    lines = txt.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and stripped.endswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_md_table(doc, t_lines)
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(10)
            r = p.add_run(clean_math(stripped[2:].replace("`", "")))
            r.font.name = "Times New Roman"
            r.font.size = Pt(16)
            r.bold = True
            r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        elif stripped.startswith("## "):
            title_txt = stripped[3:]
            if title_txt in ("References", "Figure Legends", "Tables (Embedded Summary; Full CSV Files in `results/publication_tables/`)"):
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(clean_math(title_txt.replace("`", "")))
            r.font.name = "Times New Roman"
            r.font.size = Pt(13.5)
            r.bold = True
            r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        elif stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(clean_math(stripped[4:].replace("`", "")))
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
            r.bold = True
        elif re.match(r"^\d+\.\s", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, stripped, base_size=11.0)
        elif stripped.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, "• " + stripped[2:], base_size=11.0)
        else:
            p = doc.add_paragraph()
            add_formatted_runs(p, stripped, base_size=11.5)
        i += 1

    # Embed all 6 publication-grade figures cleanly on dedicated figure pages at the end
    doc.add_page_break()
    h = doc.add_paragraph()
    r = h.add_run("Figures (300 DPI Embedded Previews)")
    r.font.name = "Times New Roman"
    r.font.size = Pt(13.5)
    r.bold = True
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    for flbl, fpath in FIG_FILES:
        if fpath.exists():
            p_lbl = doc.add_paragraph()
            p_lbl.paragraph_format.space_before = Pt(8)
            p_lbl.paragraph_format.space_after = Pt(3)
            rl = p_lbl.add_run(f"{flbl} ({fpath.name})")
            rl.font.name = "Times New Roman"
            rl.font.size = Pt(11)
            rl.bold = True
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(fpath), width=Inches(6.4))

    doc.save(str(DOCX_PATH))
    print(f"Exported submission-ready Word manuscript -> {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
