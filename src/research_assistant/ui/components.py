"""Reusable Streamlit presentation components."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape
from io import BytesIO
from typing import Any

import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Flowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from research_assistant.evaluation.schemas import EvaluationMetric, EvaluationReport
from research_assistant.models import ReportOutput
from research_assistant.observability.schemas import (
    GovernanceDashboard,
    ObservabilityEvent,
)
from research_assistant.safety.schemas import SafetyDecision


def render_query_box() -> str:
    """Render and return the user's research query."""
    with st.form("research-query-form", clear_on_submit=False):
        query = st.text_area(
            "Research question",
            placeholder="e.g. Compare competitor pricing and regional sales performance",
            height=120,
        )
        submitted = st.form_submit_button(
            "Start research", type="primary", width="stretch"
        )
    if submitted and not query.strip():
        st.error("Enter a research question before starting.")
    return query.strip() if submitted else ""


def render_status(statuses: list[str]) -> None:
    """Render the chronological agent execution status."""
    st.subheader("Agent execution status")
    if not statuses:
        st.info("No execution started yet.")
        return
    for status in statuses:
        st.write(f"✓ {status}")


def render_research_errors(errors: Sequence[str]) -> None:
    """Surface tool failures (e.g. invalid API keys) that were caught silently."""
    if not errors:
        return
    st.warning(
        "Some research tools failed and were skipped, so this report may be based on "
        "incomplete evidence. Check API keys and configuration."
    )
    for error in errors:
        st.error(f"Tool failed: {error}")


def render_streaming_output(outputs: list[str]) -> None:
    """Render incremental graph output collected during execution."""
    st.subheader("Streaming outputs")
    if not outputs:
        st.info("Results will appear here as agents complete.")
        return
    for output in outputs:
        st.markdown(output)


def render_approval(
    pending: dict[str, Any] | None,
    on_decision: Callable[[dict[str, str]], None],
) -> None:
    """Render the approval controls for a paused LangGraph interrupt."""
    if pending is None:
        return
    st.subheader("Human approval")
    st.warning("The workflow is paused and requires a decision.")
    st.markdown(f"**{pending.get('title', 'Executive report')}**")
    st.write(pending.get("executive_summary", "Review the generated report."))
    reviewer_id = st.text_input("Reviewer ID", value="human-reviewer", key="approval-reviewer")
    comments = st.text_area("Comments", key="approval-comments")
    columns = st.columns(3)
    for column, decision in zip(
        columns, ("APPROVE", "REJECT", "REQUEST_CHANGES"), strict=True
    ):
        if column.button(decision.replace("_", " "), key=f"approval-{decision}"):
            if decision != "APPROVE" and not comments.strip():
                st.error("Comments are required for rejection or requested changes.")
                return
            on_decision(
                {
                    "decision": decision,
                    "reviewer_id": reviewer_id.strip() or "human-reviewer",
                    "comments": comments.strip(),
                }
            )


def render_report(report: ReportOutput | None) -> str:
    """Render the final report and return its downloadable Markdown."""
    if report is None:
        st.info("The final report will appear here after approval.")
        return ""
    markdown = report_to_markdown(report)
    st.subheader("Final report")
    st.markdown(markdown)
    st.download_button(
        "Download report as PDF",
        data=report_to_pdf(report),
        file_name="research-report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    return markdown


def render_governance_dashboard(
    *,
    governance: GovernanceDashboard | None,
    safety_decision: SafetyDecision | None,
    approval_status: str,
    findings_confidence: float | None,
    evaluation_report: EvaluationReport | None,
    evaluation_label: str,
    evidence: Sequence[object],
    audit_events: Sequence[ObservabilityEvent],
    mcp_tools: Sequence[str],
    mcp_status: str,
    a2a_agents: Sequence[str],
    a2a_status: str,
) -> None:
    """Render Milestone 4 governance, evaluation, evidence, and protocol views."""
    st.subheader("Milestone 4 governance dashboard")
    with st.container(border=True):
        st.markdown("**Governance controls**")
        with st.container(horizontal=True):
            safety_value = safety_decision.action.value if safety_decision else "NOT RUN"
            st.metric("Safety decision", safety_value)
            st.metric("Approval status", approval_status)
            confidence_value = (
                f"{findings_confidence:.0%}" if findings_confidence is not None else "NOT RUN"
            )
            st.metric("Evidence confidence", confidence_value)
            st.metric("Audit events", governance.total_events if governance else 0)
        if safety_decision and safety_decision.findings:
            st.caption(
                "Safety findings: "
                + ", ".join(finding.category.value for finding in safety_decision.findings)
            )
        elif safety_decision:
            st.caption("Safety inspection completed without policy findings.")

    with st.container(border=True):
        st.markdown("**Evaluation panel**")
        if evaluation_report is None:
            st.info("No evaluation report is available yet.")
        else:
            st.caption(evaluation_label)
            with st.container(horizontal=True):
                for metric in EvaluationMetric:
                    value = evaluation_report.metric_averages.get(metric, 0.0)
                    label = (
                        "Hallucination-free"
                        if metric is EvaluationMetric.HALLUCINATION
                        else metric.value.replace("_", " ").capitalize()
                    )
                    st.metric(label, f"{value:.1%}")
                st.metric("Quality gate", _quality_gate_status(evaluation_report))
            if evaluation_report.errors:
                st.error("Evaluation unavailable: " + "; ".join(evaluation_report.errors))
            st.caption(
                f"{len(evaluation_report.cases)} cases · "
                f"{', '.join(evaluation_report.integrations) or 'baseline'} · "
                f"overall case status: {evaluation_report.status.value.upper()}"
            )

    evidence_rows = [_evidence_row(item, index) for index, item in enumerate(evidence, 1)]
    with st.container(border=True):
        st.markdown("**Evidence and provenance**")
        if evidence_rows:
            st.dataframe(evidence_rows, hide_index=True, width="stretch")
        else:
            st.info("Retrieved contexts and citations will appear after research completes.")

    with st.container(border=True):
        st.markdown("**MCP/A2A status**")
        protocol_columns = st.columns(2)
        with protocol_columns[0]:
            st.metric("MCP tools", len(mcp_tools))
            st.caption(mcp_status)
            if mcp_tools:
                st.write(", ".join(mcp_tools))
        with protocol_columns[1]:
            st.metric("Registered agents", len(a2a_agents))
            st.caption(a2a_status)
            if a2a_agents:
                st.write(", ".join(a2a_agents))

    with st.expander("Audit trail", icon=":material/receipt_long:"):
        if audit_events:
            st.dataframe(
                [
                    {
                        "time": event.timestamp.isoformat(timespec="seconds"),
                        "type": event.event_type.value,
                        "event": event.name,
                        "success": event.success,
                        "score": event.score,
                    }
                    for event in reversed(audit_events[-25:])
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No audit events have been recorded yet.")


def _evidence_row(value: object, index: int) -> dict[str, str]:
    """Project a validated source reference into a safe dashboard row."""
    source = getattr(value, "source", "Unknown source")
    source_type = getattr(value, "source_type", None)
    title = getattr(value, "title", None)
    locator = getattr(value, "locator", None)
    excerpt = getattr(value, "excerpt", None)
    citation_id = getattr(value, "citation_id", None)
    return {
        "citation": citation_id or f"E{index:02d}",
        "type": source_type.value if source_type is not None else "unknown",
        "source": str(title or source),
        "locator": str(locator or "-"),
        "retrieved context": str(excerpt or "-"),
    }


def _quality_gate_status(report: EvaluationReport) -> str:
    """Require every aggregate evaluation metric to meet its configured threshold."""
    for metric in EvaluationMetric:
        scores = [case.score_by_metric[metric] for case in report.cases]
        threshold = scores[0].threshold
        if report.metric_averages.get(metric, 0.0) < threshold:
            return "FAILED"
    return "PASSED"


def report_to_markdown(report: ReportOutput) -> str:
    """Render a validated report as Markdown for display and download."""
    lines = [f"# {report.title}", ""]
    for section, content in report.sections.items():
        lines.extend((f"## {section}", content, ""))
    if report.approval is not None:
        lines.extend(
            (
                "## Approval",
                f"Status: {report.approval.status.value}",
                f"Reviewer: {report.approval.reviewer_id}",
                "",
            )
        )
    return "\n".join(lines).strip() + "\n"


def report_to_pdf(report: ReportOutput) -> bytes:
    """Render a validated report as a styled PDF document."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=report.title,
        author="Research Assistant",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17324D"),
        spaceAfter=18,
    )
    section_style = ParagraphStyle(
        "ReportSection",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0B6E99"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        leading=15,
        spaceAfter=6,
    )

    story: list[Flowable] = [Paragraph(escape(report.title), title_style)]
    for section, content in report.sections.items():
        story.append(Paragraph(escape(section), section_style))
        lines = content.splitlines() or [""]
        index = 0
        while index < len(lines):
            line = lines[index]
            if _is_markdown_table_start(lines, index):
                table_lines: list[str] = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    table_lines.append(lines[index])
                    index += 1
                story.append(_markdown_table_to_pdf(table_lines, body_style))
                story.append(Spacer(1, 8))
                continue
            if line.strip():
                story.append(Paragraph(_markdown_to_pdf_text(line), body_style))
            else:
                story.append(Spacer(1, 4))
            index += 1
    if report.approval is not None:
        story.extend(
            [
                Paragraph("Approval", section_style),
                Paragraph(
                    escape(
                        f"Status: {report.approval.status.value} | "
                        f"Reviewer: {report.approval.reviewer_id}"
                    ),
                    body_style,
                ),
            ]
        )

    document.build(story)
    return buffer.getvalue()


def _is_markdown_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines) or not lines[index].strip().startswith("|"):
        return False
    divider = lines[index + 1].strip().strip("|")
    cells = [cell.strip() for cell in divider.split("|")]
    return bool(cells) and all(cell and set(cell) <= {"-", ":"} for cell in cells)


def _markdown_table_to_pdf(
    lines: list[str], body_style: ParagraphStyle
) -> Table:
    raw_rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in lines
    ]
    data_rows = [raw_rows[0], *raw_rows[2:]]
    data = [
        [Paragraph(_markdown_to_pdf_text(cell), body_style) for cell in row]
        for row in data_rows
    ]
    table = Table(data, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C4CE")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _markdown_to_pdf_text(value: str) -> str:
    escaped = escape(value)
    parts = escaped.split("**")
    return "".join(
        f"<b>{part}</b>" if index % 2 else part
        for index, part in enumerate(parts)
    )


__all__ = [
    "render_governance_dashboard",
    "render_approval",
    "render_query_box",
    "render_report",
    "render_research_errors",
    "render_status",
    "render_streaming_output",
    "report_to_pdf",
    "report_to_markdown",
]
