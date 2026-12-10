import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from datetime import datetime
from html import escape

from components.chat_panel import render_chat_panel
from analytics_page import render_analytics_page

# ── Config ──────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000/api/tickets"

PRIORITY_COLORS = {
    "Critical": "#C9372C",
    "High":     "#E56910",
    "Medium":   "#946F00",
    "Low":      "#1F845A",
}

STATUS_COLORS = {
    "Open":        "#505F79",
    "In Progress": "#0C66E4",
    "Resolved":    "#1F845A",
    "Closed":      "#6B778C",
}

CATEGORY_ICONS = {
    "Infrastructure": "🖥️",
    "Application":    "📦",
    "Database":       "🗄️",
    "Network":        "🌐",
    "Security":       "🔒",
    "Performance":    "⚡",
    "Other":          "🔧",
}

CATEGORIES = list(CATEGORY_ICONS.keys())
PRIORITIES = ["Low", "Medium", "High", "Critical"]
STATUSES   = ["Open", "In Progress", "Resolved", "Closed"]

NAV_LABELS = {
    "📊 Dashboard":     "▦\u2003Dashboard",
    "🎫 All Tickets":   "☰\u2003All Tickets",
    "➕ New Ticket":    "✚\u2003New Ticket",
    "✏️ Update Ticket": "✎\u2003Update Ticket",
    "📈 AI Analytics": "✧\u2003AI Analytics",
}

BLUES = ["#0C66E4", "#1D7AFC", "#388BFF", "#579DFF", "#85B8FF", "#09326C", "#0055CC"]

# How many items to show at a time before the "Show more" button
PAGE_SIZE   = 10   # All Tickets list
RECENT_STEP = 8    # Dashboard "Recent incidents"

# ── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IT Ops Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (modern Atlassian-style: blue + white) ────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --ink: #172B4D;  --ink-2: #44546F;  --ink-3: #6B778C;
    --line: #DCE1EA; --surface: #FFFFFF; --canvas: #F4F7FB;
    --brand: #0C66E4; --brand-hover: #0055CC; --brand-deep: #09326C;
    --tint-1: #E9F2FF; --tint-2: #CCE0FF; --focus: #388BFF;
    --shadow: 0 1px 2px rgba(9,30,66,0.08), 0 4px 14px rgba(9,30,66,0.05);
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
.stApp { background: var(--canvas); color: var(--ink); }
.stApp p, .stApp label, .stApp li, .stApp span, .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], .stDeployButton { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
    display: flex !important; visibility: visible !important; opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * { color: var(--brand) !important; }

/* Top bar */
[data-testid="stHeader"] {
    background: rgba(255,255,255,0.9) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
    min-height: 4.5rem;
    z-index: 100 !important;
}
[data-testid="stHeader"] button, [data-testid="stHeader"] svg { color: var(--ink-2) !important; }
.block-container { padding-top: 1.25rem; max-width: 1400px; }

/* ── Sidebar ─────────────────────────────────────────────── */
.stApp [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B55C4 0%, #09326C 100%);
    border-right: none;
}
.stApp [data-testid="stSidebar"] p,
.stApp [data-testid="stSidebar"] span,
.stApp [data-testid="stSidebar"] label,
.stApp [data-testid="stSidebar"] div { color: #DCE9FF; }
.stApp [data-testid="stSidebar"] button,
.stApp [data-testid="stSidebar"] button svg { color: #fff !important; fill: #fff; }
.stApp [data-testid="stSidebar"] hr { border-top: 1px solid rgba(255,255,255,0.18) !important; }

.stApp .brand { display:flex; align-items:center; gap:12px; padding:6px 0 4px; }
.stApp .brand-logo {
    width:36px; height:36px; border-radius:9px; background:#fff;
    display:flex; align-items:center; justify-content:center; font-size:1.1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}
.stApp .brand-name { font-weight:700; font-size:1.05rem; color:#fff; line-height:1.15; }
.stApp .brand-sub  { font-size:0.74rem; color:#A9C7F5; }

.stApp [data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 9px 12px; border-radius: 8px; width: 100%; cursor: pointer;
    transition: background 0.15s;
}
/* hide the radio dot (anything in the label that is not the text) */
.stApp [data-testid="stSidebar"] [role="radiogroup"] > * { width: 100% !important; }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label { display: flex !important; }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label *:not(input):not([data-testid="stMarkdownContainer"]):not([data-testid="stMarkdownContainer"] *):not(:has([data-testid="stMarkdownContainer"])) { display: none !important; }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label p { color: #CFE0FF; font-weight: 500; font-size: 0.93rem; }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,0.09); }
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(255,255,255,0.17);
    box-shadow: inset 3px 0 0 #fff;
}
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff; font-weight: 600; }

.stApp .side-title { font-size:0.78rem; font-weight:600; color:#A9C7F5; margin-bottom:8px; }
.stApp .api-pill {
    display:flex; align-items:center; gap:9px; padding:9px 12px; border-radius:8px;
    background: rgba(255,255,255,0.12); color:#fff; font-size:0.88rem; font-weight:500;
}
.stApp .api-pill .dot { width:9px; height:9px; border-radius:50%; flex:none; }
.stApp .api-note { margin-top:8px; font-size:0.76rem; color:#A9C7F5; word-break:break-word; }

/* ── Page header ─────────────────────────────────────────── */
.stApp .crumb { font-size:0.8rem; color:var(--ink-3); margin-bottom:6px; }
.stApp .page-title { font-size:1.75rem; font-weight:700; color:var(--ink); line-height:1.2; letter-spacing:-0.015em; }
.stApp .page-sub { color:var(--ink-3); margin:6px 0 0; font-size:0.92rem; }
hr { border: none !important; border-top: 1px solid var(--line) !important; margin: 1.3rem 0 !important; }

/* ── KPI metrics ─────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 4px solid var(--brand);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    box-shadow: var(--shadow);
}
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] { border-top-color: #09326C; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { border-top-color: #0C66E4; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { border-top-color: #579DFF; }
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] { border-top-color: #C9372C; }
[data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] { border-top-color: #1F845A; }
[data-testid="stMetricLabel"] p { color: var(--ink-3) !important; font-size: 0.82rem !important; font-weight: 500; }
[data-testid="stMetricValue"]   { color: var(--ink) !important; font-size: 2rem !important; font-weight: 700 !important; }

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: var(--brand);
    color: #fff;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.55rem 1.2rem;
    box-shadow: 0 1px 2px rgba(9,30,66,0.2);
    transition: background 0.15s, box-shadow 0.15s;
}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--brand-hover); color:#fff;
    box-shadow: 0 4px 12px rgba(12,102,228,0.35);
}
.stButton > button p, [data-testid="stFormSubmitButton"] > button p { color:#fff; }
.stButton > button:disabled { background: #E9EBEF; box-shadow: none; }
.stButton > button:disabled p { color: #8993A4; }

/* ── Forms & inputs ──────────────────────────────────────── */
[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1.6rem;
    box-shadow: var(--shadow);
}
.stTextInput input, .stTextArea textarea {
    background: #fff !important;
    border: 1px solid #C1CAD9 !important;
    border-radius: 8px !important;
    color: var(--ink) !important;
    transition: border-color 0.15s, box-shadow 0.15s;
}
[data-baseweb="select"] div, [data-baseweb="select"] span { color: var(--ink) !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: #8993A4 !important; }
/* Selectboxes: put the visible border on BaseWeb's inner control, not its wrapper. */
div[data-baseweb="select"] {
    background: transparent !important;
    border: 0 !important;
    min-height: 46px !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #AAB7CA !important;
    border-radius: 8px !important;
    box-shadow: inset 0 0 0 1px rgba(23,43,77,0.025) !important;
    box-sizing: border-box !important;
    min-height: 44px !important;
    padding-left: 4px;
    transition: border-color 0.15s, box-shadow 0.15s, background 0.15s;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:hover {
    border-color: #7183A0 !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--focus) !important;
    box-shadow: 0 0 0 3px rgba(56,139,255,0.22) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div > div {
    background: transparent !important;
}
.stTextInput input:hover, .stTextArea textarea:hover { border-color: #8590A2 !important; }
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--focus) !important;
    box-shadow: 0 0 0 3px rgba(56,139,255,0.25) !important;
}
[data-testid="stWidgetLabel"] p { font-size: 0.84rem; font-weight: 600; color: var(--ink-2); }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background: #fff !important; border-radius: 8px;
}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--ink) !important; background: transparent; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--tint-1) !important; }

/* ── Expanders & alerts ──────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    box-shadow: var(--shadow);
    overflow: hidden;
}
[data-testid="stExpander"] summary:hover { background: var(--tint-1); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink) !important; font-weight: 600; }
[data-testid="stAlert"] { border-radius: 8px; }

/* ── Lozenges ────────────────────────────────────────────── */
.stApp .badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.3px;
    text-transform: uppercase; vertical-align: middle;
}

/* ── Ticket cards ────────────────────────────────────────── */
.stApp .ticket-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 4px solid var(--brand);
    border-radius: 10px;
    padding: 1rem 1.3rem;
    margin-bottom: 0.7rem;
    box-shadow: var(--shadow);
    transition: box-shadow 0.15s, border-color 0.15s;
}
.stApp .ticket-card:hover { box-shadow: 0 6px 20px rgba(9,30,66,0.12); }
.stApp .ticket-key { color: var(--brand); font-size: 0.84rem; font-weight: 600; }
.stApp .ticket-meta { color: var(--ink-3); font-size: 0.8rem; }
.stApp .ticket-title { margin-top: 0.45rem; color: var(--ink); font-weight: 600; font-size: 1rem; }
.stApp .section-header { font-size: 1.02rem; font-weight: 600; color: var(--ink); margin-bottom: 0.8rem; }

/* ── Dashboard panels & bar lists ────────────────────────── */
.stApp .panel {
    background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
    padding: 1.1rem 1.3rem 0.8rem; box-shadow: var(--shadow); height: 100%;
}
.stApp .bar-row { display:grid; grid-template-columns: 105px 1fr 30px; align-items:center; gap:12px; margin-bottom:14px; }
.stApp .bar-label { font-size:0.84rem; color:var(--ink-2); font-weight:500; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.stApp .bar-track { height:10px; background:var(--tint-1); border-radius:6px; overflow:hidden; }
.stApp .bar-fill  { height:100%; border-radius:6px; }
.stApp .bar-count { font-size:0.88rem; font-weight:700; color:var(--ink); text-align:right; }

/* ── Tables ──────────────────────────────────────────────── */
.stApp .tbl-wrap { background:var(--surface); border:1px solid var(--line); border-radius:12px; overflow-x:auto; box-shadow:var(--shadow); }
.stApp .tbl { width:100%; border-collapse:collapse; font-size:0.87rem; }
.stApp .tbl th {
    text-align:left; padding:11px 16px; background:#F7F8FA; color:var(--ink-3);
    font-weight:600; font-size:0.78rem; border-bottom:2px solid var(--line); white-space:nowrap;
}
.stApp .tbl td { padding:12px 16px; border-bottom:1px solid #EEF1F6; color:var(--ink); }
.stApp .tbl tbody tr:hover { background:#F1F6FF; }
.stApp .tbl tbody tr:last-child td { border-bottom:none; }
.stApp .tbl td.mx-key { font-weight:600; color:var(--ink-2); }
.stApp .tbl td.mx-cell { text-align:center; font-weight:600; }


/* ── Application navigation bar ─────────────────────────── */
/* Keep the brand and action fully below Streamlit's own header.
   Avoid sticky positioning here: Streamlit's header can paint over the top row. */
/* ── Application navigation bar ─────────────────────────── */
.st-key-app_topbar {
    position: sticky;
    top: 4.75rem;
    z-index: 1000;
    background: rgba(255,255,255,0.97);
    border: 1px solid #DCE1EA;
    border-radius: 14px;
    padding: 0.65rem 1rem;
    margin-top: 0.5rem;
    margin-bottom: 1.25rem;
    min-height: 68px;
    box-sizing: border-box;
    overflow: visible;
    box-shadow: 0 4px 18px rgba(9,30,66,0.07);
    backdrop-filter: blur(12px);
}
.st-key-app_topbar [data-testid="stHorizontalBlock"] { align-items: center; gap: 0.75rem; }
.stApp .topbar-brand { display:flex; align-items:center; gap:10px; min-height:42px; }
.stApp .topbar-mark {
    display:flex; align-items:center; justify-content:center; width:36px; height:36px;
    border-radius:11px; color:#fff; font-size:1.1rem;
    background:linear-gradient(135deg,#635BFF 0%,#0C66E4 100%);
    box-shadow:0 4px 10px rgba(12,102,228,0.22);
}
.stApp .topbar-title { color:#172B4D; font-weight:750; font-size:0.98rem; line-height:1.15; }
.stApp .topbar-subtitle { color:#6B778C; font-size:0.72rem; margin-top:3px; }
.st-key-app_topbar [data-testid="stButton"] > button {
    min-height:42px; border-radius:11px !important;
    background:linear-gradient(135deg,#635BFF 0%,#0C66E4 100%) !important;
    color:#fff !important; border:1px solid rgba(255,255,255,0.25) !important;
    font-weight:650 !important; padding:0.55rem 1rem !important;
    box-shadow:0 5px 14px rgba(12,102,228,0.22) !important;
    white-space:nowrap;
}
.st-key-app_topbar [data-testid="stButton"] > button:hover {
    filter:brightness(1.06); transform:translateY(-1px);
    box-shadow:0 7px 18px rgba(12,102,228,0.30) !important;
}
.st-key-app_topbar [data-testid="stButton"] > button p { color:#fff !important; }

/* ── Fixed right chat drawer: independent scroll, distinct from workspace ── */
.st-key-agent_chat_drawer {
    position: fixed !important;
    top: 4.35rem !important;
    right: 0 !important;
    bottom: 0 !important;
    width: min(420px, calc(100vw - 1rem)) !important;
    height: auto !important;
    max-height: calc(100dvh - 4.35rem) !important;
    overflow-y: auto !important;
    overscroll-behavior: contain !important;
    z-index: 1000000 !important;
    box-sizing: border-box !important;
    padding: 1rem 1rem 1.2rem !important;
    background: linear-gradient(180deg, #F1F6FF 0%, #F8FAFE 42%, #F4F7FC 100%) !important;
    border-left: 3px solid #B8CDED !important;
    border-top: 1px solid #DCE4F0 !important;
    border-radius: 18px 0 0 0 !important;
    box-shadow: -16px 0 42px rgba(14,35,70,0.18) !important;
}
.st-key-agent_chat_drawer [data-testid="stVerticalBlock"] { gap: 0.55rem; }
.st-key-agent_chat_drawer [data-testid="stHorizontalBlock"] { align-items: center; gap: 0.5rem; }
/* Drawer header stays visible and the close button is always obvious. */
.st-key-agent_chat_header {
    position: sticky !important;
    top: 0 !important;
    z-index: 1000002 !important;
    background: linear-gradient(180deg, #F1F6FF 0%, #F1F6FF 90%, rgba(241,246,255,0.96) 100%) !important;
    padding: 0.2rem 0 0.35rem !important;
    margin: -0.1rem 0 0 !important;
    border-bottom: 0 !important;
}
.st-key-agent_chat_header [data-testid="stButton"] > button {
    min-width: 38px !important;
    width: 38px !important;
    height: 38px !important;
    padding: 0 !important;
    border: 1px solid #C7D7EE !important;
    border-radius: 10px !important;
    background: #FFFFFF !important;
    color: #243B5A !important;
    font-size: 1.05rem !important;
    box-shadow: 0 2px 7px rgba(23,43,77,0.09) !important;
}
.st-key-agent_chat_header [data-testid="stButton"] > button p { color: #243B5A !important; }
.st-key-agent_chat_header [data-testid="stButton"] > button:hover {
    background: #E5EFFF !important;
    border-color: #8FB4EE !important;
}
.st-key-agent_chat_drawer [data-testid="stButton"] > button {
    border-radius: 9px !important; min-height: 38px;
}
.st-key-agent_chat_drawer [data-testid="stTextArea"] textarea {
    border: 1px solid #B8C7DC !important; border-radius: 10px !important;
    background: #FFFFFF !important;
}
.stApp .chat-drawer-title { font-size: 1.08rem; font-weight: 750; color: #172B4D; }
.stApp .chat-drawer-subtitle { font-size: 0.8rem; color: #607491; margin-top: 3px; }
.stApp .chat-drawer-welcome {
    padding: 0.85rem 0.95rem; border: 1px solid #D4E1F4; border-radius: 12px;
    background: linear-gradient(135deg, #E5EFFF 0%, #F8FBFF 100%); color: #344563;
    font-size: 0.84rem; line-height: 1.5; margin: 0.25rem 0 0.4rem;
}
.stApp .chat-drawer-divider {
    border-top: 1px solid #C9D8EC; margin: 0.45rem 0 0.65rem;
}
.stApp .chat-drawer-footer-note { color:#6B778C; font-size:0.72rem; line-height:1.35; }
.st-key-agent_chat_drawer [data-testid="stChatMessage"] {
    background: #FFFFFF; border: 1px solid #D8E3F1; border-radius: 12px;
    padding: 0.45rem 0.65rem; margin-bottom: 0.4rem;
    box-shadow: 0 2px 7px rgba(23,43,77,0.035);
}
.st-key-agent_chat_drawer [data-testid="stChatMessage"] p { color: #172B4D !important; }
.st-key-agent_chat_drawer [data-testid="stForm"] {
    position: sticky !important;
    bottom: 0 !important;
    background: #FFFFFF !important;
    border: 1px solid #D1DFF0 !important;
    border-radius: 13px !important;
    padding: 0.7rem !important;
    box-shadow: 0 5px 18px rgba(9,30,66,0.09) !important;
}
.st-key-agent_chat_drawer [data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #635BFF, #0C66E4) !important;
    color: #FFFFFF !important;
}
/* Strong last-in-cascade selector for selectbox borders in normal state. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    border: 1px solid #AAB7CA !important;
    background: #FFFFFF !important;
    border-radius: 8px !important;
    box-shadow: inset 0 0 0 1px rgba(23,43,77,0.025) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover { border-color: #7183A0 !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within {
    border-color: #388BFF !important;
    box-shadow: 0 0 0 3px rgba(56,139,255,0.22) !important;
}
@media (max-width: 640px) {
    .st-key-app_topbar { padding:0.45rem 0.55rem; min-height:56px; }
    .stApp .topbar-subtitle { display:none; }
    .st-key-app_topbar [data-testid="stButton"] > button { padding:0.45rem 0.55rem !important; font-size:0.82rem; }
    .st-key-agent_chat_drawer { right:0 !important; width:min(100vw, 420px) !important; top:4.1rem !important; max-height:calc(100dvh - 4.1rem) !important; border-radius:16px 0 0 0 !important; }
}
            
/* ── Priority × Status Matrix ── */

.mx-wrap {
    width: 100%;
    overflow-x: auto;
    margin: 0.85rem 0 1.25rem;
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(23, 43, 77, 0.055);
}

.mx-table {
    width: 100%;
    min-width: 560px;
    border-collapse: separate;
    border-spacing: 0;
    table-layout: fixed;
    font-family: inherit;
}

.mx-table thead th {
    padding: 17px 20px;
    background: #F7F9FC;
    color: #526581;
    font-size: 0.82rem;
    font-weight: 650;
    text-align: center;
    border-bottom: 1px solid #DCE4EF;
    white-space: nowrap;
}

.mx-table thead th:first-child {
    width: 21%;
    text-align: left;
    padding-left: 24px;
}

.mx-table thead th:last-child {
    border-top-right-radius: 16px;
}

.mx-table tbody td {
    height: 59px;
    padding: 12px 20px;
    text-align: center;
    border-bottom: 1px solid #E8EDF5;
    border-right: 1px solid rgba(220, 228, 239, 0.75);
    font-size: 0.94rem;
    transition: filter 0.15s ease;
}

.mx-table tbody tr:last-child td {
    border-bottom: none;
}

.mx-table tbody td:last-child {
    border-right: none;
}

.mx-table tbody tr:hover td {
    filter: brightness(0.975);
}

.mx-table .mx-key {
    text-align: left;
    padding-left: 24px;
    background: #FFFFFF;
}

.mx-priority {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 6px 12px;
    min-width: 72px;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 650;
    letter-spacing: 0.01em;
}

.mx-table .mx-cell {
    font-variant-numeric: tabular-nums;
}

.mx-value {
    display: inline-block;
    min-width: 18px;
}

@media (max-width: 640px) {
    .mx-wrap {
        border-radius: 12px;
    }

    .mx-table thead th,
    .mx-table tbody td {
        padding: 12px;
    }

    .mx-table thead th:first-child,
    .mx-table .mx-key {
        padding-left: 14px;
    }
}

/* ── Dropdown arrows: make indicators clearly visible ── */
[data-testid="stSelectbox"] [data-baseweb="select"] svg,
[data-testid="stMultiSelect"] [data-baseweb="select"] svg {
    opacity: 1 !important;
    visibility: visible !important;
    display: block !important;
    color: #44546F !important;
    fill: #44546F !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] svg *,
[data-testid="stMultiSelect"] [data-baseweb="select"] svg * {
    fill: #44546F !important;
}

/* Keep dropdown indicators visible when hovering or focusing */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    cursor: pointer;
}

/* ── Search input: restore visible text cursor ── */
.stTextInput input {
    caret-color: #0C66E4 !important;
    color: #172B4D !important;
    cursor: text !important;
    pointer-events: auto !important;
}

/* Make the search field's focus state obvious */
.stTextInput input:focus {
    outline: none !important;
    border-color: #388BFF !important;
    box-shadow: 0 0 0 3px rgba(56, 139, 255, 0.22) !important;
}

/* ── Text cursor (caret): visible in every text field, incl. text areas & chat ── */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea,
.stApp [data-testid="stChatInput"] textarea,
.stApp .stTextArea textarea,
.stApp .stNumberInput input {
    caret-color: #0C66E4 !important;
}
.stApp .stTextArea textarea { cursor: text !important; color: #172B4D !important; }
/* Dropdown search boxes keep a hidden caret (they are click-to-pick, not free text) */
.stApp [data-baseweb="select"] input { caret-color: transparent !important; }

/* ── Hidden holder for the small dropdown-toggle fix script ── */
.st-key-ui_patch {
    position: absolute !important;
    width: 0 !important; height: 0 !important;
    margin: 0 !important; padding: 0 !important;
    overflow: hidden !important;
}
/* ── Chat drawer close button: always white with a dark icon ── */
html body .stApp .st-key-agent_chat_header button,
html body .stApp .st-key-agent_chat_header [data-testid="stButton"] > button,
html body .stApp .st-key-agent_chat_header [data-testid^="stBaseButton"] {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    background-image: none !important;
    border: 1px solid #C7D7EE !important;
    color: #243B5A !important;
    opacity: 1 !important;
}
html body .stApp .st-key-agent_chat_header button:hover,
html body .stApp .st-key-agent_chat_header button:focus,
html body .stApp .st-key-agent_chat_header button:focus-visible,
html body .stApp .st-key-agent_chat_header button:active {
    background: #E5EFFF !important;
    background-color: #E5EFFF !important;
    border-color: #8FB4EE !important;
    color: #243B5A !important;
    outline: none !important;
}
html body .stApp .st-key-agent_chat_header button *,
html body .stApp .st-key-agent_chat_header button svg,
html body .stApp .st-key-agent_chat_header button svg * {
    color: #243B5A !important;
    fill: #243B5A !important;
    opacity: 1 !important;
}           
</style>
""", unsafe_allow_html=True)


# ── Dropdown toggle fix ──────────────────────────────────────────────────────
# Clicking an already-open dropdown used to close it and immediately re-open it
# (flicker). This installs one capture-phase listener on the page that turns that
# second click into a clean "close". It is injected into the parent page so it
# survives Streamlit reruns, and only installs once.
with st.container(key="ui_patch"):
    components.html(
        """
        <script>
        (function () {
            var p = window.parent;
            if (!p || p.__itopsSelectFix3) return;
            p.__itopsSelectFix3 = true;

            var fix = function () {
                var SEL = '[data-baseweb="select"]';
                var openedBy = null;
                var lastHandled = 0;

                function listboxOpen() {
                    var lb = document.querySelector(
                        '[data-baseweb="popover"] [role="listbox"], ul[role="listbox"]');
                    return !!(lb && lb.getClientRects().length);
                }
                function ariaOpen(control) {
                    return control.getAttribute('aria-expanded') === 'true' ||
                           !!control.querySelector('[aria-expanded="true"]');
                }
                function closeDropdown(control) {
                    var input = control.querySelector('input');
                    if (input) {
                        input.focus();
                        input.dispatchEvent(new KeyboardEvent('keydown', {
                            key: 'Escape', code: 'Escape', keyCode: 27, which: 27,
                            bubbles: true, cancelable: true
                        }));
                    }
                    // Fallback: behave like a click outside the dropdown
                    setTimeout(function () {
                        if (!listboxOpen()) return;
                        ['mousedown', 'mouseup', 'click'].forEach(function (n) {
                            document.body.dispatchEvent(new MouseEvent(n, {
                                bubbles: true, cancelable: true, view: window
                            }));
                        });
                        if (document.activeElement && document.activeElement.blur) {
                            document.activeElement.blur();
                        }
                    }, 80);
                }

                document.addEventListener('mousedown', function (e) {
                    if (e.button !== 0) return;
                    var t = e.target;
                    var control = t && t.closest ? t.closest(SEL) : null;
                    if (!control) return;
                    var open = listboxOpen() && (
                        control.contains(document.activeElement) ||
                        ariaOpen(control) ||
                        openedBy === control
                    );
                    if (open) {
                        e.preventDefault();
                        e.stopPropagation();
                        lastHandled = Date.now();
                        openedBy = null;
                        closeDropdown(control);
                    } else {
                        openedBy = control;   // this click is about to open it
                    }
                }, true);

                // Swallow the click that follows, so it can't re-open the dropdown
                document.addEventListener('click', function (e) {
                    if (Date.now() - lastHandled > 600) return;
                    var t = e.target;
                    if (t && t.closest && t.closest(SEL)) e.stopPropagation();
                }, true);
            };

            var s = p.document.createElement('script');
            s.textContent = '(' + fix.toString() + ')();';
            p.document.head.appendChild(s);
        })();
        </script>
        """,
        height=0,
    )


# ── API helpers ──────────────────────────────────────────────────────────────

def api_get(path="", params=None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=6)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "Cannot connect to API. Is the backend running on port 8000?"
    except Exception as e:
        return None, str(e)


def api_post(data: dict):
    try:
        r = requests.post(f"{API_BASE}/", json=data, timeout=6)
        r.raise_for_status()
        return r.json(), None
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, detail
    except Exception as e:
        return None, str(e)


def api_patch(ticket_id: str, data: dict):
    try:
        r = requests.patch(f"{API_BASE}/{ticket_id}", json=data, timeout=6)
        r.raise_for_status()
        return r.json(), None
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, detail
    except Exception as e:
        return None, str(e)


def ticket_ai_post(ticket_id: str, action: str, data: dict | None = None):
    """Call a Ticket AI endpoint without saving any ticket changes."""
    if action == "similar":
        url = "http://localhost:8000/api/rag/similar"
    else:
        url = f"{API_BASE}/{ticket_id}/{action}"
    try:
        response = requests.post(
            url,
            json=data or {},
            timeout=60,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except (ValueError, AttributeError):
            detail = str(exc)
        return None, detail
    except requests.RequestException as exc:
        return None, str(exc)


def fmt_dt(iso_str: str) -> str:
    try:
        return datetime.fromisoformat(iso_str).strftime("%d %b %Y, %H:%M")
    except Exception:
        return iso_str


def priority_badge(p: str) -> str:
    c = PRIORITY_COLORS.get(p, "#6B778C")
    return f'<span class="badge" style="background:{c}1F;color:{c}">{p}</span>'


def status_badge(s: str) -> str:
    c = STATUS_COLORS.get(s, "#6B778C")
    return f'<span class="badge" style="background:{c}1F;color:{c}">{s}</span>'


# ── Display-only helpers (HTML rendering) ────────────────────────────────────

def page_header(title: str, subtitle: str):
    st.markdown(
        f'<div class="crumb">Projects / IT Ops / {title}</div>'
        f'<div class="page-title">{title}</div>'
        f'<p class="page-sub">{subtitle}</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")


def paginate(key: str, total: int, step: int, sig=None) -> int:
    """How many items to show right now. Resets to `step` when `sig` (e.g. the filters) changes."""
    if sig is not None and st.session_state.get(f"{key}_sig") != sig:
        st.session_state[f"{key}_sig"] = sig
        st.session_state[f"{key}_limit"] = step
    limit = st.session_state.setdefault(f"{key}_limit", step)
    return max(0, min(limit, total))


def _set_limit(key: str, value: int):
    st.session_state[f"{key}_limit"] = value


def more_controls(key: str, shown: int, total: int, step: int):
    """'Showing X of Y' + Show more / Show less buttons. Renders nothing for short lists."""
    if total <= step:
        return
    st.markdown(
        f'<div class="ticket-meta" style="text-align:center;margin:0.2rem 0 0.5rem">'
        f'Showing {shown} of {total}</div>',
        unsafe_allow_html=True,
    )
    can_more = shown < total
    can_less = shown > step
    if can_more and can_less:
        _, c1, c2, _ = st.columns([2, 1.3, 1.3, 2])
        c1.button("Show more", key=f"{key}_more", on_click=_set_limit,
                  args=(key, shown + step), use_container_width=True)
        c2.button("Show less", key=f"{key}_less", on_click=_set_limit,
                  args=(key, step), use_container_width=True)
    elif can_more:
        _, c, _ = st.columns([3, 2, 3])
        c.button("Show more", key=f"{key}_more", on_click=_set_limit,
                 args=(key, shown + step), use_container_width=True)
    elif can_less:
        _, c, _ = st.columns([3, 2, 3])
        c.button("Show less", key=f"{key}_less", on_click=_set_limit,
                 args=(key, step), use_container_width=True)


def bar_panel(title: str, counts: pd.DataFrame, label_col: str, color_for):
    top = max(int(counts["Count"].max()), 1)
    rows = ""
    for _, r in counts.iterrows():
        pct = int(r["Count"]) / top * 100
        rows += (
            f'<div class="bar-row"><div class="bar-label">{escape(str(r[label_col]))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.0f}%;background:{color_for(r[label_col])}"></div></div>'
            f'<div class="bar-count">{int(r["Count"])}</div></div>'
        )
    st.markdown(
        f'<div class="panel"><div class="section-header">{title}</div>{rows}</div>',
        unsafe_allow_html=True,
    )


def matrix_table(m: pd.DataFrame):
    peak = max(int(m.values.max()), 1)

    head = (
        "<th class='mx-corner'>Priority</th>"
        + "".join(
            f"<th class='mx-heading'>{escape(str(c))}</th>"
            for c in m.columns
        )
    )

    priority_styles = {
        "Low": ("#64748B", "#F1F5F9"),
        "Medium": ("#2563EB", "#EFF6FF"),
        "High": ("#D97706", "#FFFBEB"),
        "Critical": ("#DC2626", "#FEF2F2"),
    }

    body = ""

    for idx, row in m.iterrows():
        priority = str(idx)
        badge_color, badge_bg = priority_styles.get(
            priority, ("#475569", "#F1F5F9")
        )

        cells = ""

        for v in row:
            v = int(v)

            # Consistent blue heatmap intensity
            intensity = 0 if v == 0 else 0.10 + 0.78 * (v / peak)

            background = (
                "rgba(37, 99, 235, 0.035)"
                if v == 0
                else f"rgba(37, 99, 235, {intensity:.3f})"
            )

            foreground = "#64748B" if v == 0 else (
                "#FFFFFF" if intensity >= 0.48 else "#172B4D"
            )

            weight = "500" if v == 0 else "650"

            cells += (
                f'<td class="mx-cell" '
                f'style="background:{background};'
                f'color:{foreground};font-weight:{weight}">'
                f'<span class="mx-value">{v}</span>'
                f'</td>'
            )

        body += (
            f'<tr>'
            f'<td class="mx-key">'
            f'<span class="mx-priority" '
            f'style="color:{badge_color};background:{badge_bg};">'
            f'{escape(priority)}'
            f'</span>'
            f'</td>'
            f'{cells}'
            f'</tr>'
        )

    st.markdown(
        f"""
        <div class="mx-wrap">
            <table class="mx-table">
                <thead>
                    <tr>{head}</tr>
                </thead>
                <tbody>
                    {body}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ticket_table(d: pd.DataFrame):
    head = "".join(f"<th>{c}</th>" for c in d.columns)
    body = ""
    for _, r in d.iterrows():
        tds = ""
        for c in d.columns:
            v = r[c]
            empty = v is None or v == "" or (isinstance(v, float) and pd.isna(v))
            v = "—" if empty else str(v)
            if c == "ID":
                tds += f'<td><span class="ticket-key">{escape(v)}</span></td>'
            elif c == "Priority" and not empty:
                tds += f"<td>{priority_badge(v)}</td>"
            elif c == "Status" and not empty:
                tds += f"<td>{status_badge(v)}</td>"
            else:
                tds += f"<td>{escape(v)}</td>"
        body += f"<tr>{tds}</tr>"
    st.markdown(
        f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">🛡️</div>'
        '<div><div class="brand-name">IT Ops Copilot</div>'
        '<div class="brand-sub">Service management</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "🎫 All Tickets", "📈 AI Analytics", "➕ New Ticket", "✏️ Update Ticket"],
        label_visibility="collapsed",
        format_func=lambda x: NAV_LABELS[x],
    )
    st.markdown("---")


# ── Persistent top navigation and right-side agent drawer ────────────────────
if "show_chat_panel" not in st.session_state:
    st.session_state.show_chat_panel = False

with st.container(key="app_topbar"):
    nav_brand, nav_action = st.columns([6, 2], vertical_alignment="center")
    with nav_brand:
        st.markdown(
            '<div class="topbar-brand">'
            '<div class="topbar-mark">✦</div>'
            '<div><div class="topbar-title">IT Ops Copilot</div>'
            '<div class="topbar-subtitle">Incident intelligence workspace</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with nav_action:
        if st.button("✦  Chat with Agent", key="global_chat_toggle", use_container_width=True):
            st.session_state.show_chat_panel = not st.session_state.show_chat_panel
            st.rerun()

if st.session_state.show_chat_panel:
    with st.container(key="agent_chat_drawer"):
        render_chat_panel()


# ── Fetch all tickets (cached per run) ───────────────────────────────────────
@st.cache_data(ttl=10)
def fetch_all_tickets():
    data, err = api_get("", params={})
    return data or [], err


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    page_header("Dashboard", "Real-time overview of all IT incidents and tickets")

    tickets, err = fetch_all_tickets()

    if err:
        st.error(f"⚠️ {err}")
        st.stop()

    if not tickets:
        st.info("No tickets yet. Create one using **➕ New Ticket** in the sidebar.")
        st.stop()

    df = pd.DataFrame(tickets)

    total    = len(df)
    open_cnt = len(df[df["status"] == "Open"])
    crit_cnt = len(df[df["priority"] == "Critical"])
    res_cnt  = len(df[df["status"] == "Resolved"])
    inp_cnt  = len(df[df["status"] == "In Progress"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total tickets", total)
    c2.metric("Open",          open_cnt)
    c3.metric("In progress",   inp_cnt)
    c4.metric("Critical",      crit_cnt)
    c5.metric("Resolved",      res_cnt)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        cat_counts = df["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        bar_panel("By category", cat_counts, "Category",
                  lambda k: BLUES[CATEGORIES.index(k) % len(BLUES)] if k in CATEGORIES else BLUES[0])

    with col_b:
        pri_counts = df["priority"].value_counts().reset_index()
        pri_counts.columns = ["Priority", "Count"]
        bar_panel("By priority", pri_counts, "Priority", lambda k: PRIORITY_COLORS.get(k, "#6B778C"))

    with col_c:
        st_counts = df["status"].value_counts().reset_index()
        st_counts.columns = ["Status", "Count"]
        bar_panel("By status", st_counts, "Status", lambda k: STATUS_COLORS.get(k, "#6B778C"))

    st.markdown("---")
    st.markdown('<div class="section-header">Recent incidents</div>', unsafe_allow_html=True)
    recent_limit = paginate("recent", len(df), RECENT_STEP)
    recent = df.head(recent_limit)
    for _, row in recent.iterrows():
        icon = CATEGORY_ICONS.get(row["category"], "🔧")
        st.markdown(f"""
        <div class="ticket-card" style="border-left-color:{PRIORITY_COLORS.get(row['priority'], '#0C66E4')}">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <span class="ticket-key">{row['ticket_id']}</span>
                    &nbsp;&nbsp;
                    {priority_badge(row['priority'])}
                    &nbsp;
                    {status_badge(row['status'])}
                </div>
                <span class="ticket-meta">{fmt_dt(row['created_at'])}</span>
            </div>
            <div class="ticket-title">
                {icon} {row['title']}
            </div>
            <div class="ticket-meta" style="margin-top:0.3rem">
                📂 {row['category']}
                {"&nbsp;&nbsp;🖥️ " + str(row['affected_server']) if row.get('affected_server') else ""}
                {"&nbsp;&nbsp;👤 " + str(row['assignee']) if row.get('assignee') else ""}
            </div>
        </div>
        """, unsafe_allow_html=True)
    more_controls("recent", recent_limit, len(df), RECENT_STEP)

    st.markdown("---")
    st.markdown('<div class="section-header">Priority × status matrix</div>', unsafe_allow_html=True)
    if not df.empty:
        matrix = pd.crosstab(df["priority"], df["status"]).reindex(
            index=PRIORITIES, columns=STATUSES, fill_value=0
        ).fillna(0).astype(int)
        matrix_table(matrix)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: All Tickets
# ════════════════════════════════════════════════════════════════════════════
elif page == "📈 AI Analytics":
    render_analytics_page()


elif page == "🎫 All Tickets":
    page_header("All Tickets", "Browse, filter and inspect every incident ticket")

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        f_status = st.selectbox("Status", ["All"] + STATUSES)
    with fc2:
        f_priority = st.selectbox("Priority", ["All"] + PRIORITIES)
    with fc3:
        f_category = st.selectbox("Category", ["All"] + CATEGORIES)
    with fc4:
        f_search = st.text_input("🔍 Search title / ID")

    params = {}
    if f_status   != "All": params["status"]   = f_status
    if f_priority != "All": params["priority"] = f_priority
    if f_category != "All": params["category"] = f_category

    tickets, err = api_get("", params=params)
    if err:
        st.error(f"⚠️ {err}")
        st.stop()

    tickets = tickets or []

    if f_search:
        q = f_search.lower()
        tickets = [t for t in tickets if q in t["title"].lower() or q in t["ticket_id"].lower()]

    st.markdown(f"**{len(tickets)} ticket(s) found**")

    if not tickets:
        st.info("No tickets match your filters.")
    else:
        view_mode = st.radio("View", ["Cards", "Table"], horizontal=True)

        # Show a page at a time; the count resets whenever a filter changes.
        shown = paginate("tickets", len(tickets), PAGE_SIZE,
                         sig=(f_status, f_priority, f_category, f_search))
        visible = tickets[:shown]

        if view_mode == "Table":
            display_cols = ["ticket_id", "title", "category", "priority", "status", "assignee", "affected_server", "created_at"]
            df_view = pd.DataFrame(visible)[display_cols].copy()
            df_view["created_at"] = df_view["created_at"].apply(fmt_dt)
            df_view.columns = ["ID", "Title", "Category", "Priority", "Status", "Assignee", "Server", "Created"]
            ticket_table(df_view)
        else:
            for t in visible:
                icon = CATEGORY_ICONS.get(t["category"], "🔧")
                with st.expander(f"{t['ticket_id']} — {t['title']}", expanded=False):
                    st.markdown(
                        f"{priority_badge(t['priority'])}&nbsp;{status_badge(t['status'])}",
                        unsafe_allow_html=True,
                    )
                    r1, r2, r3 = st.columns(3)
                    r1.markdown(f"**Category:** {icon} {t['category']}")
                    r2.markdown(f"**Priority:** {t['priority']}")
                    r3.markdown(f"**Status:** {t['status']}")

                    r4, r5, r6 = st.columns(3)
                    r4.markdown(f"**Server:** {t.get('affected_server') or '—'}")
                    r5.markdown(f"**Assignee:** {t.get('assignee') or '—'}")
                    r6.markdown(f"**Created:** {fmt_dt(t['created_at'])}")

                    st.markdown("**Description:**")
                    st.markdown(f"> {t['description']}")

                    if t.get("resolution_notes"):
                        st.success(f"**Resolution:** {t['resolution_notes']}")

        more_controls("tickets", shown, len(tickets), PAGE_SIZE)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: New Ticket
# ════════════════════════════════════════════════════════════════════════════
elif page == "➕ New Ticket":
    page_header("Create Ticket", "Log a new IT incident or support request")

    with st.form("create_ticket_form", clear_on_submit=True):
        st.markdown('<div class="section-header">Ticket details</div>', unsafe_allow_html=True)

        f1, f2 = st.columns(2)
        with f1:
            title = st.text_input("Title *", placeholder="e.g. Database connection pool exhausted")
        with f2:
            category = st.selectbox("Category *", CATEGORIES)

        description = st.text_area(
            "Description *",
            placeholder="Describe the incident in detail...",
            height=120,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            priority = st.selectbox("Priority", PRIORITIES, index=1)
        with c2:
            affected_server = st.text_input("Affected Server", placeholder="e.g. prod-db-01")
        with c3:
            assignee = st.text_input("Assignee", placeholder="e.g. alice@corp.com")

        submitted = st.form_submit_button("Create ticket", use_container_width=True)

    if submitted:
        if not title or not description:
            st.error("Title and Description are required.")
        else:
            payload = {
                "title": title,
                "description": description,
                "category": category,
                "priority": priority,
                "affected_server": affected_server or None,
                "assignee": assignee or None,
            }
            result, err = api_post(payload)
            if err:
                st.error(f"❌ Failed to create ticket: {err}")
            else:
                st.success(f"✅ Ticket **{result['ticket_id']}** created successfully!")
                st.markdown(f"""
                <div class="ticket-card" style="margin-top:1rem;border-left-color:{PRIORITY_COLORS.get(result['priority'], '#0C66E4')}">
                    <div class="ticket-key">{result['ticket_id']}</div>
                    <div class="ticket-title" style="font-size:1.05rem">{result['title']}</div>
                    <div style="margin-top:0.5rem">
                        {priority_badge(result['priority'])}
                        &nbsp;
                        {status_badge(result['status'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.cache_data.clear()


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Update Ticket
# ════════════════════════════════════════════════════════════════════════════
elif page == "✏️ Update Ticket":
    page_header("Update Ticket", "Modify status, assignee, resolution and more")

    all_tickets, err = fetch_all_tickets()
    if err:
        st.error(f"⚠️ {err}")
        st.stop()

    if not all_tickets:
        st.info("No tickets found. Create one first.")
        st.stop()

    ticket_options = {f"{t['ticket_id']} — {t['title']}": t for t in all_tickets}
    selected_label = st.selectbox("Select Ticket", list(ticket_options.keys()))
    selected = ticket_options[selected_label]
    ai_ticket_key = selected["ticket_id"].replace("-", "_")

    st.markdown("---")

    with st.expander("Current ticket details", expanded=True):
        pc1, pc2, pc3 = st.columns(3)
        pc1.markdown(f"**Status:** {selected['status']}")
        pc2.markdown(f"**Priority:** {selected['priority']}")
        pc3.markdown(f"**Category:** {selected['category']}")
        st.markdown(f"**Description:** {selected['description']}")
        if selected.get("resolution_notes"):
            st.info(f"**Current resolution:** {selected['resolution_notes']}")

    st.markdown("---")
    st.markdown('<div class="section-header">Ticket AI (suggestions are not saved)</div>', unsafe_allow_html=True)
    ai_buttons = st.columns(4)
    ai_actions = [
        ("Summarise", "summary"),
        ("Suggest resolution", "suggest-resolution"),
        ("Suggest category/priority", "suggest-triage"),
        ("Similar past tickets", "similar"),
    ]
    for column, (label, action) in zip(ai_buttons, ai_actions):
        with column:
            if st.button(label, key=f"ticket_ai_{action}_{ai_ticket_key}", use_container_width=True):
                request_data = {}
                if action == "similar":
                    request_data = {
                        "query": f"{selected['title']}\n{selected['description']}",
                        "top_k": 5,
                    }
                result, error = ticket_ai_post(
                    selected["ticket_id"],
                    action,
                    request_data,
                )
                st.session_state[f"ticket_ai_result_{action}_{ai_ticket_key}"] = result
                st.session_state[f"ticket_ai_error_{action}_{ai_ticket_key}"] = error

    for label, action in ai_actions:
        result_key = f"ticket_ai_result_{action}_{ai_ticket_key}"
        error_key = f"ticket_ai_error_{action}_{ai_ticket_key}"
        result = st.session_state.get(result_key)
        error = st.session_state.get(error_key)
        if error:
            st.error(f"{label}: {error}")
        if not result:
            continue
        if result.get("message"):
            st.info(result["message"])
        for limitation in result.get("limitations", []):
            st.caption(limitation)
        if action == "summary" and result.get("text"):
            st.markdown("**Ticket summary (editable):**")
            summary_draft = st.text_area(
                "Edit summary",
                value=result["text"],
                key=f"ticket_ai_summary_text_{ai_ticket_key}",
                label_visibility="collapsed",
            )
            if st.button(
                "Use summary as resolution draft",
                key=f"ticket_ai_accept_summary_{ai_ticket_key}",
            ):
                st.session_state[f"ticket_resolution_notes_{ai_ticket_key}"] = summary_draft
                st.rerun()
        elif action == "suggest-resolution":
            if result.get("text"):
                st.markdown("**Suggested resolution notes (editable):**")
                st.text_area(
                    "Edit suggested resolution",
                    value=result["text"],
                    key=f"ticket_ai_resolution_text_{ai_ticket_key}",
                    label_visibility="collapsed",
                )
                if st.button(
                    "Accept into resolution notes",
                    key=f"ticket_ai_accept_resolution_{ai_ticket_key}",
                ):
                    st.session_state[f"ticket_resolution_notes_{ai_ticket_key}"] = st.session_state[
                        f"ticket_ai_resolution_text_{ai_ticket_key}"
                    ]
                    st.rerun()
        elif action == "suggest-triage" and result.get("suggestion"):
            suggestion = result["suggestion"]
            st.markdown(
                f"**Suggested:** {suggestion['category']} / {suggestion['priority']}  \n"
                f"**Reason:** {suggestion['reason']}"
            )
            if st.button(
                "Accept category and priority",
                key=f"ticket_ai_accept_triage_{ai_ticket_key}",
            ):
                st.session_state[f"ticket_category_{ai_ticket_key}"] = suggestion["category"]
                st.session_state[f"ticket_priority_{ai_ticket_key}"] = suggestion["priority"]
                st.rerun()
        if action == "similar":
            for similar in result.get("similar_tickets", []):
                st.markdown(
                    f"- **{similar['ticket_id']}** — {similar['title']} "
                    f"({similar['similarity_score']:.3f})"
                )
            if result.get("explanation"):
                st.write(result["explanation"])
        citations = result.get("citations", [])
        if citations:
            st.caption("Citations: " + ", ".join(citations))

    st.markdown("---")
    st.markdown('<div class="section-header">Apply changes</div>', unsafe_allow_html=True)

    with st.form("update_ticket_form"):
        u1, u2, u3 = st.columns(3)
        with u1:
            new_status = st.selectbox(
                "Status",
                STATUSES,
                index=STATUSES.index(selected["status"]),
                key=f"ticket_status_{ai_ticket_key}",
            )
        with u2:
            new_priority = st.selectbox(
                "Priority",
                PRIORITIES,
                index=PRIORITIES.index(selected["priority"]),
                key=f"ticket_priority_{ai_ticket_key}",
            )
        with u3:
            new_category = st.selectbox(
                "Category",
                CATEGORIES,
                index=CATEGORIES.index(selected["category"]),
                key=f"ticket_category_{ai_ticket_key}",
            )

        u4, u5 = st.columns(2)
        with u4:
            new_server = st.text_input("Affected Server", value=selected.get("affected_server") or "")
        with u5:
            new_assignee = st.text_input("Assignee", value=selected.get("assignee") or "")

        new_title = st.text_input("Title", value=selected["title"])
        new_description = st.text_area("Description", value=selected["description"], height=100)
        resolution_notes_key = f"ticket_resolution_notes_{ai_ticket_key}"
        if resolution_notes_key not in st.session_state:
            st.session_state[resolution_notes_key] = selected.get("resolution_notes") or ""
        new_resolution = st.text_area(
            "Resolution Notes",
            placeholder="Required when resolving a ticket",
            height=80,
            key=resolution_notes_key,
        )

        update_btn = st.form_submit_button("Save changes", use_container_width=True)

    if update_btn:
        payload = {
            "title":            new_title,
            "description":      new_description,
            "status":           new_status,
            "priority":         new_priority,
            "category":         new_category,
            "affected_server":  new_server or None,
            "assignee":         new_assignee or None,
            "resolution_notes": new_resolution or None,
        }
        result, err = api_patch(selected["ticket_id"], payload)
        if err:
            st.error(f"❌ Update failed: {err}")
        else:
            st.success(f"✅ Ticket **{result['ticket_id']}** updated — Status: **{result['status']}**")
            st.cache_data.clear()