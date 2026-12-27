"""Export approved/active campaign plan as a clean PDF report via ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_campaign_pdf(campaign: dict, plan: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Spend It Right — {campaign.get('title', 'Campaign Plan')}",
    )
    styles = getSampleStyleSheet()
    accent = colors.HexColor("#0F766E")
    dark = colors.HexColor("#0F172A")
    muted = colors.HexColor("#475569")
    soft = colors.HexColor("#F1F5F9")

    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=dark, fontSize=18, spaceAfter=4)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=accent, fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], textColor=dark, fontSize=9.2, leading=13)
    small = ParagraphStyle("Small", parent=styles["Normal"], textColor=muted, fontSize=7.8, leading=10.5)

    s = plan.get("summary", {})
    elems = []
    elems.append(Paragraph("SPEND IT RIGHT — AI CAMPAIGN SPENDING PLAN", ParagraphStyle("Eyebrow", textColor=accent, fontSize=8.5, spaceAfter=2)))
    elems.append(Paragraph(campaign.get("title", "Influencer Campaign Plan"), h1))
    elems.append(Paragraph(f"<b>Status:</b> {campaign.get('status', 'draft').upper()} &nbsp;|&nbsp; <b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; <b>Objective:</b> {campaign.get('objective', '')}", small))
    elems.append(Spacer(1, 6))
    elems.append(Paragraph(f"<b>Campaign Brief:</b> {campaign.get('brief', '')}", body))
    elems.append(Spacer(1, 8))

    # Summary KPI table
    kpi_data = [
        ["Budget (INR)", "Allocated (INR)", "Unallocated", "Est. Views (80% Range)", "Est. Engagement", "Est. CPM / CPE"],
        [
            f"Rs. {s.get('budget_inr', 0):,}",
            f"Rs. {s.get('allocated_inr', 0):,}",
            f"Rs. {s.get('unallocated_inr', 0):,}",
            f"{s.get('total_predicted_views', 0):,}\n({s.get('total_views_low_80', 0):,} - {s.get('total_views_high_80', 0):,})",
            f"{s.get('total_predicted_engagement', 0):,}",
            f"Rs. {s.get('estimated_cpm_inr', 0):.0f} CPM\nRs. {s.get('estimated_cpe_inr', 0):.2f} CPE",
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[28 * mm, 29 * mm, 25 * mm, 42 * mm, 26 * mm, 28 * mm])
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), dark),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.5),
        ("BACKGROUND", (0, 1), (-1, 1), soft),
        ("FONTSIZE", (0, 1), (-1, 1), 8.2),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elems.append(kpi_tbl)

    elems.append(Paragraph("Recommended Creator Allocations (Anonymized IDs · Simulated INR Pricing)", h2))
    rows = [["Creator ID", "Niche / Tier", "Posts", "Alloc. (INR)", "Pred. Views (80% CQR)", "Pred. Eng.", "CPM", "Trust / Fit"]]
    for c in plan.get("selected_creators", []):
        rows.append([
            c["creator_id"],
            f"{c['primary_topic'][:18]}\n{c['sim_tier']}",
            str(c["posts_allocated"]),
            f"Rs. {c['allocated_inr']:,}",
            f"{c['expected_total_views']:,}\n({c['expected_views_low_80']:,}-{c['expected_views_high_80']:,})",
            f"{c['expected_total_engagement']:,}",
            f"Rs. {c['predicted_cpm_inr']:.0f}",
            f"{c['audit']['trust_assessment']}\n{c['audit']['brand_suitability']}",
        ])
    alloc_tbl = Table(rows, colWidths=[19 * mm, 33 * mm, 11 * mm, 23 * mm, 35 * mm, 18 * mm, 15 * mm, 24 * mm], repeatRows=1)
    alloc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), accent),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.2),
        ("FONTSIZE", (0, 1), (-1, -1), 7.0),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elems.append(alloc_tbl)

    why = plan.get("why_this_plan", {})
    elems.append(Paragraph("Why This Plan?", h2))
    for bullet in why.get("strongest_opportunities", []):
        elems.append(Paragraph(f"• {bullet}", body))
    elems.append(Spacer(1, 4))
    elems.append(Paragraph("Key Risks & Trade-Offs", h2))
    for bullet in why.get("main_risks", []) + why.get("tradeoffs", []):
        elems.append(Paragraph(f"• {bullet}", body))

    elems.append(Spacer(1, 8))
    elems.append(Paragraph(
        "<b>Disclosures:</b> All creator IDs are anonymized (no real names or contact info). "
        "INR pricing and creator tiers are simulated commercial assumptions for planning demonstration. "
        "Predictions come from a trained LightGBM+XGBoost ensemble with Split CQR 80% intervals on public "
        "YouTube India historical data (ending 2018-06-13). Anomaly flags indicate review priority, never proven fraud. "
        "No real payments or creator outreach are executed by this export.",
        small,
    ))

    doc.build(elems)
    return buf.getvalue()
