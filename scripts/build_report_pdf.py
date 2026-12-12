from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ACCENT = colors.HexColor("#16697A")
TEXT = colors.HexColor("#1F2933")
MUTED = colors.HexColor("#52606D")
LIGHT_FILL = colors.HexColor("#F5F7FA")
GRID = colors.HexColor("#D9E2EC")


def clean_inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    return escaped


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_table_separator(line: str) -> bool:
    cells = split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def table_col_widths(headers: list[str], doc_width: float) -> list[float]:
    if len(headers) <= 1:
        return [doc_width]
    if len(headers) == 4:
        return [doc_width * 0.40, doc_width * 0.20, doc_width * 0.20, doc_width * 0.20]
    if len(headers) == 5:
        return [doc_width * 0.32, doc_width * 0.17, doc_width * 0.17, doc_width * 0.17, doc_width * 0.17]
    if len(headers) == 6:
        return [doc_width * 0.24] + [doc_width * 0.152] * 5
    return [doc_width / len(headers)] * len(headers)


def make_styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=ACCENT,
            alignment=TA_CENTER,
            spaceAfter=10,
        )
    )
    base.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=22,
        )
    )
    base.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=ACCENT,
            spaceBefore=14,
            spaceAfter=7,
        )
    )
    base.add(
        ParagraphStyle(
            name="Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=TEXT,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            name="ReportBullet",
            parent=base["Body"],
            leftIndent=13,
            firstLineIndent=-8,
        )
    )
    base.add(
        ParagraphStyle(
            name="CodeBlock",
            parent=base["Body"],
            fontName="Courier",
            fontSize=8,
            leading=10,
            backColor=LIGHT_FILL,
            borderColor=GRID,
            borderPadding=6,
            borderWidth=0.5,
            spaceBefore=3,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            name="TableHeader",
            parent=base["Body"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.white,
            alignment=TA_LEFT,
        )
    )
    base.add(
        ParagraphStyle(
            name="TableCell",
            parent=base["Body"],
            fontSize=8,
            leading=10,
            spaceAfter=0,
        )
    )
    return base


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 0.45 * inch, "Diabetic Retinopathy Detection Report")
    canvas.drawRightString(letter[0] - doc.rightMargin, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(markdown_path: Path, output_path: Path) -> None:
    styles = make_styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Diabetic Retinopathy Detection Report",
        author="Zukhriddin Fakhriddinov",
    )
    story = [
        Paragraph("Diabetic Retinopathy Detection Report", styles["ReportTitle"]),
        Paragraph("EfficientNet-B0 first version, SCC training run, and evaluation summary", styles["ReportSubtitle"]),
    ]

    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []
    pending_numbered: list[str] = []

    def flush_numbered() -> None:
        if not pending_numbered:
            return
        items = [ListItem(Paragraph(clean_inline(item), styles["Body"])) for item in pending_numbered]
        story.append(ListFlowable(items, bulletType="1", leftIndent=18, bulletFontName="Helvetica", bulletFontSize=9))
        story.append(Spacer(1, 4))
        pending_numbered.clear()

    while i < len(lines):
        line = lines[i].rstrip()

        if line.startswith("```"):
            if in_code:
                story.append(Paragraph("<br/>".join(html.escape(x) for x in code_lines), styles["CodeBlock"]))
                code_lines = []
                in_code = False
            else:
                flush_numbered()
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not line:
            flush_numbered()
            i += 1
            continue

        if line.startswith("# "):
            i += 1
            continue

        if line.startswith("## "):
            flush_numbered()
            heading = clean_inline(line[3:])
            if line[3:] in {"SCC Resource Estimate", "Metrics To Report After Training", "Limitations"}:
                story.append(PageBreak())
            story.append(Paragraph(heading, styles["SectionHeading"]))
            i += 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and is_table_separator(lines[i + 1]):
            flush_numbered()
            headers = split_table_row(line)
            rows: list[list[Paragraph]] = [[Paragraph(clean_inline(cell), styles["TableHeader"]) for cell in headers]]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([Paragraph(clean_inline(cell), styles["TableCell"]) for cell in split_table_row(lines[i])])
                i += 1
            col_widths = table_col_widths(headers, doc.width)
            table = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
                        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_FILL]),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 9))
            continue

        if line.startswith("- "):
            flush_numbered()
            story.append(Paragraph(f"&bull; {clean_inline(line[2:])}", styles["ReportBullet"]))
            i += 1
            continue

        numbered = re.match(r"^\d+\.\s+(.*)$", line)
        if numbered:
            pending_numbered.append(numbered.group(1))
            i += 1
            continue

        flush_numbered()
        story.append(Paragraph(clean_inline(line), styles["Body"]))
        i += 1

    flush_numbered()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("docs/report.md"))
    parser.add_argument("--output", type=Path, default=Path("docs/diabetic_retinopathy_detection_report.pdf"))
    args = parser.parse_args()
    build_pdf(args.input, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
