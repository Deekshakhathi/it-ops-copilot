"""Streamlit page for the data-grounded IT Ops Analytics Studio."""

from collections.abc import Callable
from typing import Any

import pandas as pd
import requests
import streamlit as st

ANALYTICS_API = "http://localhost:8000/api/analytics"

CHART_TITLES = {
    "priority": "Tickets by priority",
    "status": "Tickets by status",
    "category": "Tickets by category",
    "monthly": "Monthly ticket volume",
    "resolution_by_category": "Average resolution time by category (hours)",
    "assignee_workload": "Ticket workload by assignee",
}


def _draw_bar_chart(aggregates: dict[str, Any], chart_id: str) -> None:
    rows = aggregates.get("charts", {}).get(chart_id, [])
    if not rows:
        st.info("There is not enough data for this chart.")
        return
    frame = pd.DataFrame(rows).rename(columns={"label": "Group", "value": "Value"})
    st.bar_chart(frame.set_index("Group"), y="Value", use_container_width=True)


def _draw_monthly_chart(aggregates: dict[str, Any]) -> None:
    rows = aggregates.get("charts", {}).get("monthly", [])
    if not rows:
        st.info("There is not enough date data for this chart.")
        return
    frame = pd.DataFrame(rows).rename(columns={"label": "Month", "value": "Tickets"})
    st.line_chart(frame.set_index("Month"), y="Tickets", use_container_width=True)


def _draw_priority(aggregates: dict[str, Any]) -> None:
    _draw_bar_chart(aggregates, "priority")


def _draw_status(aggregates: dict[str, Any]) -> None:
    _draw_bar_chart(aggregates, "status")


def _draw_category(aggregates: dict[str, Any]) -> None:
    _draw_bar_chart(aggregates, "category")


def _draw_resolution_by_category(aggregates: dict[str, Any]) -> None:
    _draw_bar_chart(aggregates, "resolution_by_category")


def _draw_assignee_workload(aggregates: dict[str, Any]) -> None:
    _draw_bar_chart(aggregates, "assignee_workload")


CHART_DRAWERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "priority": _draw_priority,
    "status": _draw_status,
    "category": _draw_category,
    "monthly": _draw_monthly_chart,
    "resolution_by_category": _draw_resolution_by_category,
    "assignee_workload": _draw_assignee_workload,
}


def _get_examples() -> list[str]:
    try:
        response = requests.get(f"{ANALYTICS_API}/examples", timeout=10)
        response.raise_for_status()
        examples = response.json().get("examples", [])
        if isinstance(examples, list) and all(isinstance(item, str) for item in examples):
            return examples
    except requests.RequestException:
        st.warning("Example prompts are unavailable because the analytics API could not be reached.")
    except ValueError:
        st.warning("The analytics API returned invalid example prompts.")
    return []


def _select_example_prompt(example: str) -> None:
    st.session_state["analytics_prompt"] = example


def _markdown_report(report: dict[str, Any], prompt: str, aggregates: dict[str, Any]) -> str:
    lines = [
        f"# {report.get('title', 'IT Operations Report')}",
        "",
        f"**Analysis prompt:** {prompt}",
        "",
        "## Executive summary",
        "",
        report.get("executive_summary", ""),
        "",
        "## Key findings",
        "",
        *[f"- {finding}" for finding in report.get("key_findings", [])],
        "",
        "## Recommendations",
        "",
        *[f"- {recommendation}" for recommendation in report.get("recommendations", [])],
        "",
        "## Limitations",
        "",
        *[f"- {limitation}" for limitation in report.get("limitations", [])],
        "",
        "## Data scope",
        "",
        f"- Rows analysed: {aggregates.get('data_scope', {}).get('row_count', 0)}",
        f"- Date range: {aggregates.get('data_scope', {}).get('date_range', {})}",
        f"- Missing fields: {aggregates.get('data_scope', {}).get('missing_fields', {})}",
        f"- Charts: {', '.join(report.get('chart_ids', []))}",
    ]
    return "\n".join(lines)


def render_analytics_page() -> None:
    """Render the AI Analytics Studio prompt, report, charts, and export."""
    st.markdown(
        '<div class="crumb">Projects / IT Ops / Intelligence</div>'
        '<div class="page-title">AI Analytics Studio</div>'
        '<p class="page-sub">Python computes verified ticket aggregates; AI explains the results.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    examples = _get_examples()
    with st.container(border=True):
        st.markdown("#### What would you like to analyse?")
        prompt = st.text_area(
            "Enter your analysis prompt",
            placeholder="Example: Compare resolution time by category and describe the data limitations.",
            height=120,
            key="analytics_prompt",
            label_visibility="collapsed",
        )
        if examples:
            with st.expander("Try an example prompt"):
                for index, example in enumerate(examples):
                    st.button(
                        example,
                        key=f"analytics_example_{index}",
                        use_container_width=True,
                        on_click=_select_example_prompt,
                        args=(example,),
                    )
        variant = st.selectbox(
            "Prompt strategy",
            ["zero_shot", "few_shot", "cot_style"],
            format_func=lambda value: value.replace("_", " ").title(),
        )
        generate = st.button(
            "✨ Generate analysis",
            type="primary",
            use_container_width=True,
        )

    if generate:
        if not prompt or len(prompt.strip()) < 8:
            st.warning("Enter a little more detail about the analysis you want.")
        else:
            with st.spinner("Computing ticket aggregates and preparing your report..."):
                try:
                    response = requests.post(
                        f"{ANALYTICS_API}/report",
                        json={"prompt": prompt.strip(), "variant": variant},
                        timeout=90,
                    )
                    response.raise_for_status()
                    st.session_state.analytics_result = response.json()
                    st.session_state.analytics_last_prompt = prompt.strip()
                except requests.Timeout:
                    st.error("The analytics request timed out. Check the backend and try again.")
                except requests.HTTPError as exc:
                    try:
                        detail = exc.response.json().get("detail", str(exc))
                    except (ValueError, AttributeError):
                        detail = str(exc)
                    st.error(str(detail))
                except requests.RequestException as exc:
                    st.error(f"Could not reach the analytics API: {exc}")

    result = st.session_state.get("analytics_result")
    if not result:
        st.info("Your analysis will appear here. Start with an example prompt or write your own.")
        return

    report = result.get("report", {})
    aggregates = result.get("aggregates_used", {})
    scope = aggregates.get("data_scope", {})
    status_label = "Deterministic report (no LLM configured)" if result.get("used_fallback") else "LLM-assisted report"
    st.markdown("---")
    st.markdown(f"### {report.get('title', 'IT Operations Report')}")
    st.caption(
        f"{status_label} · {scope.get('row_count', 0)} ticket records · "
        f"Prompt: {st.session_state.get('analytics_last_prompt', '')}"
    )

    st.markdown("#### Executive summary")
    st.write(report.get("executive_summary", "No summary was generated."))

    findings = report.get("key_findings", [])
    if findings:
        st.markdown("#### Key findings")
        for finding in findings:
            st.markdown(f"- {finding}")

    chart_ids = [
        chart_id
        for chart_id in result.get("chart_ids", report.get("chart_ids", []))
        if chart_id in CHART_DRAWERS
    ]
    if chart_ids:
        st.markdown("#### Visual analysis")
        columns = st.columns(2)
        for index, chart_id in enumerate(chart_ids):
            with columns[index % 2]:
                st.markdown(f"**{CHART_TITLES[chart_id]}**")
                CHART_DRAWERS[chart_id](aggregates)

    recommendations = report.get("recommendations", [])
    if recommendations:
        st.markdown("#### Recommendations")
        for index, recommendation in enumerate(recommendations, start=1):
            st.markdown(f"{index}. {recommendation}")

    limitations = report.get("limitations", [])
    if limitations:
        st.markdown("#### Limitations")
        for limitation in limitations:
            st.markdown(f"- {limitation}")

    with st.expander("Data used"):
        st.json(aggregates)

    st.download_button(
        "⬇ Download report (Markdown)",
        data=_markdown_report(
            report,
            st.session_state.get("analytics_last_prompt", ""),
            aggregates,
        ),
        file_name="it_ops_analytics_report.md",
        mime="text/markdown",
    )
