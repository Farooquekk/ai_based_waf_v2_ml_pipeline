"""
AIWAF Enterprise Security Operations Console
Real-time threat analytics, inline mitigation, and IP access control.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime

# Fix Windows Proactor Event Loop socket reset bug (WinError 10054)
if sys.platform.startswith("win"):
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "aiwaf_traffic.jsonl")
BLOCKLIST_PATH = os.path.join(PROJECT_ROOT, "logs", "ip_blocklist.json")
PROXY_API = os.getenv("AIWAF_PROXY_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AIWAF Security Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# THEME STATE & ADAPTIVE DESIGN TOKENS
# ══════════════════════════════════════════════════════════════════════════════
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

is_dark = st.session_state.theme == "Dark"

if is_dark:
    bg_app = "#090d16"
    bg_panel = "#0f172a"
    bg_sidebar = "#090d16"
    bg_input = "#1e293b"
    border = "#1e293b"
    border_strong = "#334155"
    text_primary = "#f8fafc"
    text_secondary = "#94a3b8"
    text_tertiary = "#64748b"
    shadow = "rgba(0,0,0,0.4)"
    chart_bg = "rgba(0,0,0,0)"
    chart_grid = "#1e293b"
    chart_text = "#94a3b8"
else:
    bg_app = "#f8fafc"
    bg_panel = "#ffffff"
    bg_sidebar = "#ffffff"
    bg_input = "#f1f5f9"
    border = "#e2e8f0"
    border_strong = "#cbd5e1"
    text_primary = "#0f172a"
    text_secondary = "#334155"
    text_tertiary = "#64748b"
    shadow = "rgba(0,0,0,0.05)"
    chart_bg = "rgba(0,0,0,0)"
    chart_grid = "#f1f5f9"
    chart_text = "#475569"

accent = "#2563eb"
success = "#16a34a"
danger = "#dc2626"

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    .stApp {{
        background-color: {bg_app} !important;
        color: {text_primary} !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: {bg_app} !important;
    }}
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {bg_sidebar} !important;
        border-right: 1px solid {border} !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: {text_primary} !important;
    }}
    .sidebar-caption {{
        color: {text_tertiary} !important;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 14px;
        margin-bottom: 4px;
    }}

    /* Global Input & Code Box Overrides to match theme */
    .stTextInput input, .stNumberInput input, div[data-baseweb="select"] > div {{
        background-color: {bg_input} !important;
        color: {text_primary} !important;
        border: 1px solid {border_strong} !important;
        border-radius: 6px !important;
    }}
    code, pre, .stCodeBlock {{
        background-color: {bg_input} !important;
        color: {text_primary} !important;
        border: 1px solid {border} !important;
    }}

    /* Header Bar */
    .soc-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 20px;
        background: {bg_panel};
        border: 1px solid {border};
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px {shadow};
    }}
    .soc-title {{
        font-size: 16px;
        font-weight: 700;
        color: {text_primary};
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: {bg_input};
        color: {text_secondary};
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid {border};
    }}
    .status-pill.live {{
        color: {success};
        border-color: rgba(22, 163, 74, 0.35);
    }}
    .live-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: {success};
        box-shadow: 0 0 6px {success};
    }}

    /* KPI Grid */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 14px;
        margin-bottom: 20px;
    }}
    .kpi-card {{
        background: {bg_panel};
        border: 1px solid {border};
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 2px {shadow};
    }}
    .kpi-label {{
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: {text_tertiary};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 24px;
        font-weight: 700;
        color: {text_primary};
        line-height: 1.1;
        margin-bottom: 4px;
    }}
    .kpi-sub {{
        font-size: 11px;
        color: {text_secondary};
        font-family: 'JetBrains Mono', monospace;
    }}

    /* Panels */
    .soc-panel {{
        background: {bg_panel};
        border: 1px solid {border};
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 1px 2px {shadow};
    }}
    .soc-panel-title {{
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: {text_secondary};
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {bg_input} !important;
        color: {text_primary} !important;
        border: 1px solid {border_strong} !important;
        border-radius: 6px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }}
    .stButton > button:hover {{
        border-color: {accent} !important;
        color: {accent} !important;
    }}
</style>
""", unsafe_allow_html=True)


def load_telemetry() -> pd.DataFrame:
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame()
    records = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except Exception:
                pass
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_blocklist() -> dict:
    if not os.path.exists(BLOCKLIST_PATH):
        return {}
    try:
        with open(BLOCKLIST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def style_plotly(fig: go.Figure, height: int = 280) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=chart_bg,
        plot_bgcolor=chart_bg,
        font=dict(color=chart_text, family="Plus Jakarta Sans", size=11),
        margin=dict(t=10, b=10, l=10, r=10),
        xaxis=dict(gridcolor=chart_grid, linecolor=border, tickfont=dict(family="JetBrains Mono", size=10)),
        yaxis=dict(gridcolor=chart_grid, linecolor=border, tickfont=dict(family="JetBrains Mono", size=10)),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR CONTROLS
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("### 🛡️ AIWAF Console")
st.sidebar.caption("Enterprise Threat Telemetry v2.4")

theme_choice = st.sidebar.radio("Theme Mode", ["Dark", "Light"], index=0 if is_dark else 1, horizontal=True)
if theme_choice != st.session_state.theme:
    st.session_state.theme = theme_choice
    st.rerun()

st.sidebar.markdown("<div class='sidebar-caption'>Navigation</div>", unsafe_allow_html=True)
nav = st.sidebar.radio(
    "NavMenu",
    ["Threat Intelligence", "Live Ingestion Feed", "Forensics & Vectors", "IP Access Control", "Retraining Pipeline"],
    label_visibility="collapsed"
)

st.sidebar.markdown("<div class='sidebar-caption'>Gateway Target</div>", unsafe_allow_html=True)
st.sidebar.code(f"{PROXY_API}", language="bash")

st.sidebar.markdown("<div class='sidebar-caption'>System Actions</div>", unsafe_allow_html=True)

col_b1, col_b2 = st.sidebar.columns(2)
with col_b1:
    if st.button("🧹 Clear Logs", use_container_width=True):
        try:
            httpx.get(f"{PROXY_API}/waf/reset", timeout=3.0)
            st.sidebar.success("Logs reset!")
            time.sleep(0.3)
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

with col_b2:
    if st.button("🔄 Hot Reload", use_container_width=True):
        try:
            r = httpx.post(f"{PROXY_API}/waf/reload", timeout=3.0)
            if r.status_code == 200:
                st.sidebar.success("Models reloaded!")
            else:
                st.sidebar.warning(f"HTTP {r.status_code}")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

st.sidebar.markdown("<div class='sidebar-caption'>Manual Refresh</div>", unsafe_allow_html=True)
if st.sidebar.button("⚡ Refresh View", use_container_width=True):
    st.rerun()

df_logs = load_telemetry()

# Status Bar
st.markdown(f"""
<div class="soc-header">
    <div class="soc-title">
        🛡️ AIWAF Security Operations Center
    </div>
    <div style="display:flex; gap:10px; align-items:center;">
        <span class="status-pill">{datetime.utcnow().strftime('%H:%M:%S')} UTC</span>
        <span class="status-pill live"><span class="live-dot"></span>12 / 12 LAYERS ACTIVE</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 1: THREAT INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
if nav == "Threat Intelligence":
    if df_logs.empty:
        st.markdown(f"""
        <div class="soc-panel" style="text-align:center; padding: 48px 20px;">
            <div style="font-size: 15px; font-weight: 600; color: {text_secondary}; margin-bottom: 6px;">Awaiting Telemetry Data</div>
            <div style="font-size: 12px; color: {text_tertiary}; font-family: 'JetBrains Mono', monospace;">
                Send requests to {PROXY_API} or run the test suite to populate metrics.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        total = len(df_logs)
        blocked = int(df_logs["is_malicious"].sum())
        allowed = total - blocked
        block_rate = (blocked / total) * 100 if total > 0 else 0.0
        avg_lat = df_logs["latency_ms"].mean()
        p95_lat = df_logs["latency_ms"].quantile(0.95) if total > 1 else avg_lat

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Inspected</div>
                <div class="kpi-value">{total:,}</div>
                <div class="kpi-sub">HTTP Gateway</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Allowed Traffic</div>
                <div class="kpi-value" style="color:{success};">{allowed:,}</div>
                <div class="kpi-sub">Clean Baseline</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Blocked Threats</div>
                <div class="kpi-value" style="color:{danger};">{blocked:,}</div>
                <div class="kpi-sub">403 Forbidden</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Block Ratio</div>
                <div class="kpi-value">{block_rate:.1f}%</div>
                <div class="kpi-sub">{"Elevated Risk" if block_rate > 20 else "Nominal Operating"}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Inference Latency</div>
                <div class="kpi-value">{avg_lat:.2f} <span style="font-size:13px;color:{text_tertiary};">ms</span></div>
                <div class="kpi-sub">P95: {p95_lat:.2f} ms</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            st.markdown('<div class="soc-panel"><div class="soc-panel-title">Threat Classification Breakdown</div>', unsafe_allow_html=True)
            df_threats = df_logs[df_logs["is_malicious"]].copy()
            if not df_threats.empty:
                df_threats["clean_type"] = df_threats["attack_type"].replace("", "Pattern / Scanner Rule")
                counts = df_threats["clean_type"].value_counts().reset_index()
                counts.columns = ["Attack Vector", "Count"]

                fig_donut = go.Figure(data=[go.Pie(
                    labels=counts["Attack Vector"],
                    values=counts["Count"],
                    hole=0.6,
                    marker=dict(colors=["#ef4444", "#f97316", "#eab308", "#8b5cf6", "#ec4899", "#3b82f6"]),
                )])
                st.plotly_chart(style_plotly(fig_donut, height=270), use_container_width=True)
            else:
                st.info("No threat signatures detected in the current telemetry window.")
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="soc-panel"><div class="soc-panel-title">Traffic Velocity Timeline</div>', unsafe_allow_html=True)
            df_timeline = df_logs.set_index("timestamp").resample("1min")["is_malicious"].agg(
                Total="count",
                Blocked="sum"
            ).reset_index()
            df_timeline["Allowed"] = df_timeline["Total"] - df_timeline["Blocked"]

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(x=df_timeline["timestamp"], y=df_timeline["Allowed"], name="Allowed", marker_color=success))
            fig_bar.add_trace(go.Bar(x=df_timeline["timestamp"], y=df_timeline["Blocked"], name="Blocked", marker_color=danger))
            fig_bar.update_layout(barmode="stack", bargap=0.3)
            st.plotly_chart(style_plotly(fig_bar, height=270), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 2: LIVE INGESTION FEED
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "Live Ingestion Feed":
    st.markdown('<div class="soc-panel"><div class="soc-panel-title">Request Telemetry Stream</div>', unsafe_allow_html=True)
    if not df_logs.empty:
        col_f1, col_f2 = st.columns([1, 3])
        with col_f1:
            verdict_filter = st.selectbox("Status Filter", ["All Requests", "Blocked (Threats)", "Allowed (Clean)"])
        with col_f2:
            search_str = st.text_input("Filter URI, IP, or Rule", placeholder="e.g. /checkout or 127.0.0.1")

        df_view = df_logs.copy()
        if verdict_filter == "Blocked (Threats)":
            df_view = df_view[df_view["is_malicious"] == True]
        elif verdict_filter == "Allowed (Clean)":
            df_view = df_view[df_view["is_malicious"] == False]

        if search_str:
            df_view = df_view[
                df_view["url"].str.contains(search_str, case=False, na=False) |
                df_view["client_ip"].str.contains(search_str, case=False, na=False) |
                df_view["blocked_by"].str.contains(search_str, case=False, na=False)
            ]

        df_display = df_view.sort_values(by="timestamp", ascending=False)[
            ["timestamp", "method", "url", "client_ip", "is_malicious", "confidence", "attack_type", "latency_ms", "blocked_by"]
        ]

        st.dataframe(
            df_display.style.map(
                lambda v: f"color: {danger}; font-weight: 600;" if v is True else f"color: {success};",
                subset=["is_malicious"]
            ).format({
                "confidence": "{:.1%}",
                "latency_ms": "{:.2f} ms"
            }),
            use_container_width=True,
            height=560,
        )
    else:
        st.info("Log stream is empty.")
    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 3: FORENSICS & VECTORS
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "Forensics & Vectors":
    if df_logs.empty or df_logs["is_malicious"].sum() == 0:
        st.info("No threat logs available for forensics.")
    else:
        df_attacks = df_logs[df_logs["is_malicious"]].copy()
        c1, c2 = st.columns(2)

        with c1:
            st.markdown('<div class="soc-panel"><div class="soc-panel-title">Top Attacking Client IPs</div>', unsafe_allow_html=True)
            top_ips = df_attacks["client_ip"].value_counts().reset_index()
            top_ips.columns = ["Client IP", "Attacks"]
            top_ips = top_ips.head(8).sort_values("Attacks")

            fig_ip = go.Figure(go.Bar(
                x=top_ips["Attacks"], y=top_ips["Client IP"], orientation="h",
                marker=dict(color=danger)
            ))
            st.plotly_chart(style_plotly(fig_ip, height=290), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="soc-panel"><div class="soc-panel-title">Enforcing Defense Layer</div>', unsafe_allow_html=True)
            layers = df_attacks["blocked_by"].value_counts().reset_index()
            layers.columns = ["Defense Engine", "Hits"]

            fig_layers = go.Figure(go.Bar(
                x=layers["Defense Engine"], y=layers["Hits"],
                marker=dict(color=accent)
            ))
            st.plotly_chart(style_plotly(fig_layers, height=290), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 4: IP ACCESS CONTROL
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "IP Access Control":
    c_form, c_table = st.columns([1, 2])

    with c_form:
        st.markdown('<div class="soc-panel"><div class="soc-panel-title">Add IP Blacklist Entry</div>', unsafe_allow_html=True)
        target_ip = st.text_input("IP Address", "192.168.1.100")
        reason = st.text_input("Enforcement Reason", "Manual SOC Analyst Ban")
        duration = st.number_input("Ban Duration (seconds)", min_value=60, value=3600, step=60)

        if st.button("🚫 Ban Address Now", use_container_width=True):
            try:
                resp = httpx.post(f"{PROXY_API}/waf/ban/{target_ip}?reason={reason}&duration={duration}", timeout=4.0)
                if resp.status_code == 200:
                    st.success(f"IP {target_ip} banned successfully.")
                    time.sleep(0.4)
                    st.rerun()
                else:
                    st.error(f"Ban request returned HTTP {resp.status_code}")
            except Exception as e:
                st.error(f"Ban request failed: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

    with c_table:
        st.markdown('<div class="soc-panel"><div class="soc-panel-title">Active IP Blacklist</div>', unsafe_allow_html=True)
        blocklist = load_blocklist()
        if not blocklist:
            st.info("No IP addresses are currently under active ban.")
        else:
            for ip, info in list(blocklist.items()):
                b1, b2, b3 = st.columns([2, 3, 1])
                b1.code(ip)
                b2.caption(f"{info.get('reason', 'Blocked')}")
                if b3.button("Unban", key=f"unban_{ip}", use_container_width=True):
                    try:
                        resp = httpx.delete(f"{PROXY_API}/waf/unban/{ip}", timeout=4.0)
                        if resp.status_code == 200:
                            st.success(f"Unbanned {ip}")
                            time.sleep(0.4)
                            st.rerun()
                    except Exception as e:
                        st.error(f"Unban error: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 5: RETRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "Retraining Pipeline":
    st.markdown('<div class="soc-panel"><div class="soc-panel-title">Continuous ML Retraining & Ingestion</div>', unsafe_allow_html=True)
    st.write("Trigger automated ingestion of production traffic logs into the Isolation Forest & Deep Autoencoder baseline.")

    min_samples = st.number_input("Minimum Required Benign Samples", min_value=1, value=1)

    if st.button("🚀 Trigger Auto-Retraining Now", use_container_width=True):
        worker_script = os.path.join(PROJECT_ROOT, "08_retraining", "01_retrain_worker.py")
        with st.spinner("Executing retraining worker..."):
            res = subprocess.run(
                [sys.executable, worker_script, "--min-samples", str(min_samples)],
                capture_output=True,
                text=True
            )
            if res.returncode == 0:
                st.success("Retraining Completed Successfully!")
                st.code(res.stdout)
            else:
                st.error("Retraining Encountered an Error:")
                st.code(res.stderr or res.stdout)
    st.markdown('</div>', unsafe_allow_html=True)