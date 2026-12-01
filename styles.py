"""UI theme, KPI cards, provenance badges, and Plotly styling for Disaster Command."""

from __future__ import annotations

import html
import streamlit as st

NAVY_BG = "#0B1426"
CARD_BG = "#111E36"
CARD_BORDER = "#1F3356"
ORANGE_ACCENT = "#FF7A1A"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"

PROVENANCE_META = {
    "MODEL_OUTPUT": ("Model Output (COCO YOLO)", "#38BDF8", "rgba(56, 189, 248, 0.14)"),
    "EXPERIMENTAL_HEURISTIC": ("Experimental Heuristic", "#FF7A1A", "rgba(255, 122, 26, 0.16)"),
    "SIMULATED": ("SIMULATED DATA", "#FACC15", "rgba(250, 204, 21, 0.16)"),
    "REAL_INPUT": ("User / EXIF / OSM Input", "#34D399", "rgba(52, 211, 153, 0.15)"),
    "SYNTHETIC": ("SYNTHETIC DEMO IMAGE", "#C084FC", "rgba(192, 132, 252, 0.16)"),
}


def inject_css() -> None:
    """Inject dark navy + orange command-centre styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {NAVY_BG};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #08101E;
            border-right: 1px solid {CARD_BORDER};
        }}
        .cmd-header {{
            background: linear-gradient(135deg, #101D35 0%, #0B1426 100%);
            border: 1px solid {CARD_BORDER};
            border-left: 4px solid {ORANGE_ACCENT};
            border-radius: 10px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .cmd-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin: 0;
            letter-spacing: -0.01em;
        }}
        .cmd-subtitle {{
            font-size: 0.9rem;
            color: {TEXT_MUTED};
            margin-top: 0.25rem;
        }}
        .kpi-card {{
            background-color: {CARD_BG};
            border: 1px solid {CARD_BORDER};
            border-top: 3px solid {ORANGE_ACCENT};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {TEXT_MUTED};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
        }}
        .kpi-foot {{
            font-size: 0.76rem;
            color: {TEXT_MUTED};
            margin-top: 0.35rem;
        }}
        .panel-card {{
            background-color: {CARD_BG};
            border: 1px solid {CARD_BORDER};
            border-radius: 10px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
        }}
        .rec-card {{
            background-color: {CARD_BG};
            border: 1px solid {CARD_BORDER};
            border-left: 4px solid {ORANGE_ACCENT};
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }}
        .prov-badge {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
            letter-spacing: 0.02em;
        }}
        .honesty-box {{
            background-color: rgba(255, 122, 26, 0.09);
            border: 1px solid rgba(255, 122, 26, 0.45);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #FDE68A;
            margin-bottom: 0.9rem;
        }}
        div.stButton > button[kind="primary"] {{
            background-color: {ORANGE_ACCENT};
            color: #08101E;
            font-weight: 700;
            border: none;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: #FF9240;
            color: #08101E;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def provenance_badge_html(kind: str, custom_label: str | None = None) -> str:
    """Return an HTML badge indicating model output, experimental heuristic, or simulated data."""
    default_label, color, bg = PROVENANCE_META.get(
        kind, ("Unclassified", TEXT_MUTED, "rgba(148,163,184,0.15)")
    )
    label = html.escape(custom_label or default_label)
    return (
        f'<span class="prov-badge" style="color:{color};background:{bg};'
        f'border:1px solid {color};">{label}</span>'
    )


def render_header(title: str, subtitle: str, badges: list[tuple[str, str | None]] | None = None) -> None:
    """Render a consistent dark-navy command header."""
    badge_html = ""
    if badges:
        badge_html = "<div style='margin-top:0.5rem;'>" + "".join(
            provenance_badge_html(k, lbl) for k, lbl in badges
        ) + "</div>"
    st.markdown(
        f"""
        <div class="cmd-header">
            <div class="cmd-title">{html.escape(title)}</div>
            <div class="cmd-subtitle">{html.escape(subtitle)}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, footnote: str = "", badge_kind: str | None = None) -> None:
    """Render a styled KPI metric card."""
    badge = provenance_badge_html(badge_kind) if badge_kind else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-foot">{badge} {html.escape(footnote)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_honesty_notice(text: str) -> None:
    """Render a prominent honesty / limitation notice."""
    st.markdown(
        f'<div class="honesty-box">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int = 330):
    """Apply consistent dark navy + orange layout to Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(17, 30, 54, 0.9)",
        plot_bgcolor="rgba(11, 20, 38, 0.65)",
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=dict(l=32, r=20, t=42, b=32),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_PRIMARY)),
    )
    fig.update_xaxes(gridcolor="#1F3356", zerolinecolor="#1F3356")
    fig.update_yaxes(gridcolor="#1F3356", zerolinecolor="#1F3356")
    return fig
