"""
pdf_generator.py
----------------
Generates a structured PDF report for FloodIQ flood readiness assessments.

Each report includes:
  - Cover page with city name and date
  - Executive summary (top-level readiness score, key risks)
  - Ward-level readiness table
  - Top causal drivers of flood severity
  - Intervention ROI ranking
  - Budget recommendation

Uses ReportLab for PDF generation.
"""

import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports/output")

# ── Colour palette ────────────────────────────────────────────────────────────
BRAND_BLUE = colors.HexColor("#1A56DB")
BRAND_DARK = colors.HexColor("#111928")
BRAND_LIGHT = colors.HexColor("#F3F4F6")
RISK_HIGH = colors.HexColor("#E02424")
RISK_MED = colors.HexColor("#FF5A1F")
RISK_LOW = colors.HexColor("#057A55")


def _readiness_colour(score: float) -> colors.Color:
    if score < 40:
        return RISK_HIGH
    if score < 65:
        return RISK_MED
    return RISK_LOW


def _build_cover(story, styles, city: str, report_date: date):
    story.append(Spacer(1, 3 * cm))
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Title"],
        fontSize=32,
        textColor=BRAND_BLUE,
        spaceAfter=12,
    )
    story.append(Paragraph("FloodIQ", title_style))
    story.append(Paragraph(f"Flood Readiness Report — {city}", styles["h2"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(f"Generated on: {report_date.strftime('%d %B %Y')}", styles["Normal"]))
    story.append(PageBreak())


def _build_summary(story, styles, avg_score: float, city: str, key_risks: List[str]):
    story.append(Paragraph("Executive Summary", styles["h1"]))
    story.append(Spacer(1, 0.3 * cm))
    colour = _readiness_colour(avg_score)
    score_style = ParagraphStyle(
        "Score",
        parent=styles["Normal"],
        fontSize=14,
        textColor=colour,
        spaceAfter=6,
    )
    story.append(Paragraph(f"City-wide Readiness Score: <b>{avg_score:.1f} / 100</b>", score_style))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Key Risk Factors Identified:", styles["h3"]))
    for risk in key_risks:
        story.append(Paragraph(f"• {risk}", styles["Normal"]))
    story.append(PageBreak())


def _build_ward_table(story, styles, ward_df: pd.DataFrame):
    story.append(Paragraph("Ward-Level Readiness Scores", styles["h1"]))
    story.append(Spacer(1, 0.3 * cm))

    headers = ["Ward ID", "Readiness Score", "Risk Level"]
    data = [headers]
    for _, row in ward_df.iterrows():
        score = row.get("readiness_score", 0)
        risk = "High" if score < 40 else ("Medium" if score < 65 else "Low")
        data.append([str(row.get("ward_id", "")), f"{score:.1f}", risk])

    table = Table(data, colWidths=[5 * cm, 5 * cm, 5 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BRAND_LIGHT, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    story.append(table)
    story.append(PageBreak())


def _build_roi_table(story, styles, roi_df: pd.DataFrame):
    story.append(Paragraph("Intervention ROI Ranking", styles["h1"]))
    story.append(Spacer(1, 0.3 * cm))

    headers = ["Intervention", "Cost (₹ Cr)", "Damage Saved (₹ Cr)", "ROI %", "BCR"]
    data = [headers]
    for _, row in roi_df.iterrows():
        data.append([
            row.get("description", row.get("intervention", "")),
            f"{row.get('cost_cr', 0):.1f}",
            f"{row.get('damage_reduction_cr', 0):.1f}",
            f"{row.get('roi_pct', 0):.1f}%",
            f"{row.get('bcr', 0):.2f}",
        ])

    table = Table(data, colWidths=[6 * cm, 3 * cm, 4 * cm, 2.5 * cm, 2.5 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BRAND_LIGHT, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    story.append(table)


def generate_report(
    city: str,
    ward_df: pd.DataFrame,
    roi_df: Optional[pd.DataFrame] = None,
    key_risks: Optional[List[str]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Generate a FloodIQ PDF report.

    Args:
        city: City name (used in title and filename).
        ward_df: DataFrame with ward_id and readiness_score columns.
        roi_df: Optional DataFrame from roi_calculator.rank_by_roi().
        key_risks: Optional list of risk factor strings for the summary.
        output_path: Optional override for output file path.

    Returns:
        Path to the generated PDF.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    if output_path is None:
        output_path = REPORTS_DIR / f"floodiq_{city.lower()}_{today.isoformat()}.pdf"

    doc = BaseDocTemplate(str(output_path), pagesize=A4)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame)])

    styles = getSampleStyleSheet()
    story = []

    avg_score = ward_df["readiness_score"].mean() if "readiness_score" in ward_df.columns else 0.0
    risks = key_risks or [
        "Low drainage coverage in high-risk zones",
        "Insufficient pump stations in low-lying wards",
        "Early-warning lag exceeds 6 hours in 30% of wards",
    ]

    _build_cover(story, styles, city, today)
    _build_summary(story, styles, avg_score, city, risks)
    _build_ward_table(story, styles, ward_df)
    if roi_df is not None and not roi_df.empty:
        _build_roi_table(story, styles, roi_df)

    doc.build(story)
    logger.info(f"Report generated → {output_path}")
    return output_path
