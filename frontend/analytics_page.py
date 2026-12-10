"""Streamlit page for prompt-driven IT operations analytics."""
import requests
import pandas as pd
import streamlit as st

ANALYTICS_API = "http://localhost:8000/api/analytics/generate"

CHART_TITLES = {
    "priority": "Tickets by priority",
    "status": "Tickets by status",
    "category": "Tickets by category",
    "monthly": "Monthly ticket trend",
    "resolution_by_category": "Average resolution time by category (hours)",
    "assignee_workload": "Ticket workload by assignee",
}


def _render_chart(chart_id: str, rows: list[dict]):
    if not rows:
        st.info("There is not enough data for this chart.")
        return
    frame = pd.DataFrame(rows).rename(columns={"label": "Group", "value": "Count"})
    frame = frame.set_index("Group")
    if chart_id == "monthly":
        st.line_chart(frame, y="Count", use_container_width=True)
    else:
        st.bar_chart(frame, y="Count", use_container_width=True)

def _select_example_prompt(example: str):
    st.session_state["analytics_prompt"] = example

def render_analytics_page():
    st.markdown(
        '<div class="crumb">Projects / IT Ops / Intelligence</div>'
        '<div class="page-title">AI Analytics Studio</div>'
        '<p class="page-sub">Turn a question about your IT tickets into data-backed analysis, charts and recommendations.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    examples = [
        "Analyse critical and high-priority tickets. Identify the main risks and recommend actions.",
        "Show how ticket volume changes month by month and explain the trend.",
        "Compare ticket volumes across categories and identify the biggest areas of concern.",
        "Analyse resolution time by category and identify where resolution takes longest.",
        "Prepare an overall IT operations report with key findings and recommendations.",
        "Compare assignee workloads and highlight any uneven distribution.",
    ]
    with st.container(border=True):
        st.markdown("#### What would you like to analyse?")
        prompt = st.text_area(
            "Enter your analysis prompt",
            placeholder="Example: Analyse critical incidents, recurring categories and resolution patterns. Generate charts and practical recommendations.",
            height=125,
            key="analytics_prompt",
            label_visibility="collapsed",
        )
        with st.expander("Try an example prompt"):
            for i, example in enumerate(examples):
                st.button(
                    example, 
                    key=f"analytics_example_{i}", 
                    use_container_width=True,
                    on_click=_select_example_prompt,
                    args=(example,),
                )
        generate = st.button("✨ Generate analysis", type="primary", use_container_width=True)

    if generate:
        if not prompt or len(prompt.strip()) < 8:
            st.warning("Enter a little more detail about the analysis you want.")
        else:
            with st.spinner("Analysing ticket data and generating your report..."):
                try:
                    response = requests.post(
                        ANALYTICS_API,
                        json={"prompt": prompt.strip()},
                        timeout=90,
                    )
                    if response.status_code >= 400:
                        try:
                            detail = response.json().get("detail", response.text)
                        except ValueError:
                            detail = response.text
                        if isinstance(detail, dict):
                            detail = detail.get("message", str(detail))
                        st.error(str(detail))
                    else:
                        st.session_state.analytics_result = response.json()
                        st.session_state.analytics_last_prompt = prompt.strip()
                except requests.Timeout:
                    st.error("The analytics request timed out. Check the backend terminal and try again.")
                except requests.RequestException as exc:
                    st.error(f"Could not reach the analytics API: {exc}")

    result = st.session_state.get("analytics_result")
    if not result:
        st.info("Your generated analysis will appear here. Start with one of the example prompts or write your own.")
        return

    report = result.get("report", {})
    metrics = result.get("metrics", {})
    charts = result.get("charts", {})
    st.markdown("---")
    st.markdown(f"### {report.get('report_title', 'Generated IT Operations Report')}")
    st.caption(
        f"Based on {result.get('ticket_count_analysed', 0)} ticket records · "
        f"Prompt: {st.session_state.get('analytics_last_prompt', '')}"
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Total tickets", metrics.get("total_tickets", 0))
    metric_cols[1].metric("Resolved / closed", metrics.get("resolved_tickets", 0))
    metric_cols[2].metric("Unresolved", metrics.get("unresolved_tickets", 0))
    metric_cols[3].metric("Critical unresolved", metrics.get("critical_unresolved", 0))

    st.markdown("#### Executive summary")
    st.write(report.get("executive_summary", "No summary was generated."))

    findings = report.get("key_findings", [])
    if findings:
        st.markdown("#### Key findings")
        for item in findings:
            st.markdown(f"- {item}")

    selected_charts = report.get("chart_ids", [])
    if selected_charts:
        st.markdown("#### Visual analysis")
        cols = st.columns(2)
        for index, chart_id in enumerate(selected_charts):
            with cols[index % 2]:
                st.markdown(f"**{CHART_TITLES.get(chart_id, chart_id)}**")
                _render_chart(chart_id, charts.get(chart_id, []))

    recommendations = report.get("recommendations", [])
    if recommendations:
        st.markdown("#### AI recommendations")
        for index, item in enumerate(recommendations, start=1):
            st.markdown(f"{index}. {item}")

    limitations = report.get("limitations", [])
    if limitations:
        with st.expander("Data limitations and caveats"):
            for item in limitations:
                st.markdown(f"- {item}")

    # A simple Markdown export is useful immediately; PDF export can be added
    # as a follow-on once the report structure is validated with real prompts.
    export_lines = [
        f"# {report.get('report_title', 'IT Operations Report')}",
        f"\nPrompt: {st.session_state.get('analytics_last_prompt', '')}",
        "\n## Executive summary\n",
        report.get("executive_summary", ""),
        "\n## Key findings\n",
        *[f"- {x}" for x in findings],
        "\n## Recommendations\n",
        *[f"- {x}" for x in recommendations],
        "\n## Metrics\n",
        f"- Total tickets: {metrics.get('total_tickets', 0)}",
        f"- Resolved/closed: {metrics.get('resolved_tickets', 0)}",
        f"- Unresolved: {metrics.get('unresolved_tickets', 0)}",
        f"- Critical unresolved: {metrics.get('critical_unresolved', 0)}",
    ]
    st.download_button(
        "⬇ Download report (Markdown)",
        data="\n".join(export_lines),
        file_name="it_ops_analytics_report.md",
        mime="text/markdown",
    )
