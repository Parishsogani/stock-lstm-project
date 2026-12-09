"""Reusable Streamlit styling and presentation helpers for the market desk."""
from html import escape

import streamlit as st


COLORS = {
    "background": "#F4F6FA",
    "sidebar": "#E9EEF6",
    "card": "#FFFFFF",
    "blue": "#4568DC",
    "purple": "#8875D9",
    "teal": "#20A89E",
    "green": "#16A36A",
    "red": "#E45B65",
    "text": "#263248",
    "muted": "#778399",
    "grid": "rgba(89, 107, 134, 0.12)",
}


def apply_premium_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        :root {
            color-scheme: light;
            --canvas: #F4F6FA;
            --sidebar: #E9EEF6;
            --card: #FFFFFF;
            --blue: #4568DC;
            --purple: #8875D9;
            --teal: #20A89E;
            --green: #16A36A;
            --red: #E45B65;
            --ink: #263248;
            --muted: #778399;
            --line: rgba(57, 76, 105, 0.09);
            --shadow: 0 12px 32px rgba(48, 67, 102, 0.07);
        }
        html, body, [class*="st-"], [data-testid="stAppViewContainer"] {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 88% 0%, rgba(136, 117, 217, 0.14), transparent 24%),
                radial-gradient(ellipse at 8% 12%, rgba(69, 104, 220, 0.07), transparent 22%),
                linear-gradient(150deg, #F7F8FC 0%, #F1F4FA 100%);
            color: #263248;
        }
        [data-testid="stHeader"] {
            height: 0;
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E9EEF6 0%, #E6ECF5 100%);
            border-right: 1px solid rgba(57, 76, 105, 0.08);
        }
        [data-testid="stSidebar"] > div:first-child {
            width: 17rem;
            padding: 1rem 0.8rem 1.25rem;
        }
        section.main > div.block-container {
            max-width: 1540px;
            padding: 0.65rem clamp(1rem, 2.2vw, 2.2rem) 3rem;
        }
        h1, h2, h3, h4 { color: #263248; letter-spacing: -0.035em; }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] { color: #778399; }
        .brand-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: 1rem; padding: 0.35rem 0 1rem; margin-bottom: 1.1rem;
            border-bottom: 1px solid rgba(57, 76, 105, 0.09);
        }
        .brand-lockup { display: flex; align-items: center; gap: 0.72rem; }
        .brand-mark {
            display: grid; width: 42px; height: 42px; place-items: center;
            border-radius: 14px; color: white; font-weight: 800; font-size: 1.1rem;
            background: linear-gradient(140deg, #4568DC, #8875D9);
            box-shadow: 0 8px 18px rgba(69, 104, 220, 0.22);
        }
        .brand-copy { display: grid; gap: 0.12rem; }
        .brand-copy strong { color: #263248; font-size: 0.91rem; }
        .brand-copy span { color: #778399; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.14em; }
        .market-pill {
            display: inline-flex; align-items: center; gap: 0.45rem;
            padding: 0.46rem 0.7rem; border: 1px solid rgba(32, 168, 158, 0.15);
            border-radius: 999px; background: rgba(255,255,255,0.68);
            color: #607087; font-size: 0.72rem; font-weight: 650;
        }
        .market-pill i {
            width: 7px; height: 7px; border-radius: 50%; background: #20A89E;
            box-shadow: 0 0 0 4px rgba(32,168,158,0.1);
        }
        .page-heading {
            position: relative; overflow: hidden; margin: 0.15rem 0 1rem;
            padding: 1.05rem 1.25rem;
            border: 1px solid rgba(69, 104, 220, 0.08); border-radius: 20px;
            background:
                radial-gradient(ellipse at 92% -10%, rgba(136,117,217,0.16), transparent 38%),
                radial-gradient(ellipse at 58% 120%, rgba(69,104,220,0.08), transparent 35%),
                linear-gradient(115deg, rgba(255,255,255,0.98), rgba(238,243,252,0.96));
            box-shadow: 0 10px 26px rgba(48,67,102,0.065);
        }
        .page-heading::after {
            content: "";
            position: absolute;
            width: 180px;
            height: 180px;
            right: -82px;
            top: -118px;
            border: 1px solid rgba(69,104,220,0.09);
            border-radius: 50%;
            box-shadow: 0 0 0 18px rgba(69,104,220,0.025), 0 0 0 36px rgba(136,117,217,0.018);
        }
        .page-heading__eyebrow {
            color: #4568DC; font-size: 0.66rem; font-weight: 750;
            letter-spacing: 0.15em; text-transform: uppercase;
        }
        .page-heading h1 {
            margin: 0.25rem 0 0.18rem; color: #263248;
            font-size: clamp(1.42rem, 2.2vw, 1.82rem); line-height: 1.12;
        }
        .page-heading p { max-width: 760px; margin: 0; color: #778399; font-size: 0.84rem; }
        [data-testid="stMetric"] {
            min-height: 96px; padding: 0.86rem 1rem; overflow: hidden;
            border: 1px solid rgba(57,76,105,0.075); border-radius: 14px;
            background:
                linear-gradient(145deg, rgba(255,255,255,0.98), rgba(248,250,254,0.96));
            box-shadow: 0 7px 18px rgba(48,67,102,0.052);
            transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px); border-color: rgba(69,104,220,0.18);
            box-shadow: 0 13px 28px rgba(48,67,102,0.09);
        }
        [data-testid="stMetricLabel"] { color: #778399 !important; font-size: 0.77rem; font-weight: 600; }
        [data-testid="stMetricValue"] { color: #263248 !important; font-size: 1.42rem !important; font-weight: 750; }
        [data-testid="stMetricDelta"] { font-size: 0.75rem; }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
            overflow: hidden; border: 1px solid rgba(57,76,105,0.07);
            border-radius: 14px; background: rgba(255,255,255,0.96);
            box-shadow: 0 8px 22px rgba(48,67,102,0.046);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px;
        }
        [data-testid="stExpander"] {
            border: 1px solid rgba(57,76,105,0.09); border-radius: 13px;
            background: rgba(255,255,255,0.78);
        }
        [data-testid="stAlert"] { border-radius: 13px; border: 1px solid rgba(57,76,105,0.08); }
        [data-testid="stWidgetLabel"] p { color: #596a81; font-weight: 600; }
        [data-testid="stTextInput"] input, [data-testid="stDateInput"] input {
            border-radius: 11px; border-color: rgba(57,76,105,0.12); background: #fff;
        }
        [data-baseweb="select"] > div { border-radius: 11px; border-color: rgba(57,76,105,0.12); }
        div.stButton > button, [data-testid="stDownloadButton"] button {
            min-height: 2.55rem; border-radius: 11px; border-color: rgba(69,104,220,0.16);
            color: #435675; font-weight: 650; transition: transform 150ms ease, box-shadow 150ms ease;
        }
        div.stButton > button:hover, [data-testid="stDownloadButton"] button:hover {
            transform: translateY(-1px); border-color: rgba(69,104,220,0.34);
            box-shadow: 0 7px 18px rgba(48,67,102,0.1);
        }
        div.stButton > button[kind="primary"] {
            color: #fff; border-color: #4568DC;
            background: linear-gradient(115deg, #4568DC, #6C75D8);
        }
        div.stButton > button[kind="primary"]:hover {
            color: #fff; border-color: #3D5FCB;
            background: linear-gradient(115deg, #3D5FCB, #7565CB);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            color: #596a81; font-size: 0.67rem; font-weight: 750;
            letter-spacing: 0.13em; text-transform: uppercase;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
            margin: 0.1rem 0; padding: 0.43rem 0.6rem; border: 1px solid transparent;
            border-radius: 10px; transition: background 140ms ease, border-color 140ms ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
            border-color: rgba(69,104,220,0.12); background: rgba(255,255,255,0.6);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            border-color: rgba(69,104,220,0.15); background: rgba(255,255,255,0.78);
        }
        .sidebar-data-card {
            margin-top: 1rem; padding: 0.85rem; border: 1px solid rgba(69,104,220,0.1);
            border-radius: 13px; background: linear-gradient(130deg, #fff, #f3f5fc);
        }
        .sidebar-data-card strong { display: block; color: #4568DC; font-size: 0.63rem; letter-spacing: 0.12em; }
        .sidebar-data-card span { display: block; margin-top: 0.25rem; color: #64748b; font-size: 0.71rem; line-height: 1.45; }
        .signal-card {
            padding: 1rem 1.15rem; border: 1px solid rgba(69,104,220,0.12);
            border-radius: 15px; background: linear-gradient(120deg, #fff, #f5f7fd);
            box-shadow: 0 8px 22px rgba(48,67,102,0.05);
        }
        .signal-card__label { color: #778399; font-size: 0.66rem; font-weight: 750; letter-spacing: 0.12em; }
        .signal-card__value { margin-top: 0.25rem; color: #263248; font-size: 1.15rem; font-weight: 750; }
        .section-label {
            margin: 1.2rem 0 0.5rem; color: #52647e; font-size: 0.8rem;
            font-weight: 750; letter-spacing: 0.035em;
        }
        .chat-bubble {
            max-width: 88%; margin: 0.45rem 0; padding: 0.8rem 1rem;
            border-radius: 15px; color: #35445b; font-size: 0.88rem; line-height: 1.55;
            background: #fff; box-shadow: 0 5px 16px rgba(48,67,102,0.06);
        }
        .chat-bubble--user {
            margin-left: auto; color: #fff;
            background: linear-gradient(120deg, #4568DC, #6C75D8);
        }
        .stProgress > div > div > div > div { background: linear-gradient(90deg, #4568DC, #20A89E); }
        @media (max-width: 760px) {
            section.main > div.block-container { padding: 0.8rem 0.75rem 2.5rem; }
            .brand-row { align-items: flex-start; flex-direction: column; }
            .page-heading { border-radius: 15px; }
            [data-testid="stMetric"] { min-height: 92px; padding: 0.8rem; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after { scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_heading(eyebrow, title, description):
    st.markdown(
        f"""
        <section class="page-heading">
          <div class="page-heading__eyebrow">{escape(eyebrow)}</div>
          <h1>{escape(title)}</h1>
          <p>{escape(description)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_section_label(label):
    st.markdown(
        f'<div class="section-label">{escape(label)}</div>',
        unsafe_allow_html=True,
    )
