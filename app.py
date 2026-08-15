"""
================================================================================
 BANK RETENTION AI — Executive Banking Analytics Dashboard
 Customer Engagement & Product Utilization Analytics for Retention Strategy
 Built with Streamlit • Plotly • Scikit-learn
 Author: Maria Oliviya A
================================================================================
Run with:  streamlit run app.py

Expected files in the same folder as this script:
  - European_Bank_Cleaned.csv
  - bank_churn_model.pkl
  - feature_importance.csv
  - kpi_summary.csv
All file access is wrapped in graceful error handling — the dashboard will
still render (with clear notices) if a file is missing or malformed.
================================================================================
"""

import os
import io
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

warnings.filterwarnings("ignore")

# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="BANK RETENTION AI | Executive Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# FILE PATHS
# ==============================================================================
DATA_PATH = "European_Bank_Cleaned.csv"
MODEL_PATH = "bank_churn_model.pkl"
FEATURE_IMPORTANCE_PATH = "feature_importance.csv"
KPI_SUMMARY_PATH = "kpi_summary.csv"

# ==============================================================================
# THEME / COLOR PALETTE
# ==============================================================================
NAVY = "#071A3D"
NAVY_LIGHT = "#0F2C5C"
ROYAL_BLUE = "#1B4FA0"
ROYAL_BLUE_LIGHT = "#2E6BD6"
EMERALD = "#0FBE84"
EMERALD_LIGHT = "#3EDDA6"
GOLD = "#D4AF37"
GOLD_LIGHT = "#F1D97A"
SOFT_WHITE = "#EAF0FA"
DANGER = "#E5484D"
DANGER_LIGHT = "#FF7A7F"
MUTED = "#8CA0C7"

CHART_COLORWAY = [ROYAL_BLUE_LIGHT, EMERALD, GOLD, DANGER_LIGHT, "#8E7CC3", "#4FC3D9", MUTED]

PLOTLY_TEMPLATE = "plotly_dark"

# ==============================================================================
# CUSTOM CSS — GLASSMORPHISM / LUXURY BANKING THEME
# ==============================================================================
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', 'Poppins', sans-serif;
    }}

    .stApp {{
        background: radial-gradient(circle at 10% 0%, {NAVY_LIGHT} 0%, {NAVY} 45%, #030B1D 100%);
        color: {SOFT_WHITE};
    }}

    #MainMenu, footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background: rgba(0,0,0,0);
    }}

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #04122B 0%, #071A3D 55%, #0A234F 100%);
        border-right: 1px solid rgba(212,175,55,0.25);
    }}
    section[data-testid="stSidebar"] * {{
        color: {SOFT_WHITE} !important;
    }}
    .sidebar-logo {{
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: 0.5px;
        background: linear-gradient(90deg, {GOLD_LIGHT}, {GOLD});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 0.6rem 0 0.1rem 0;
        text-align: center;
    }}
    .sidebar-sub {{
        text-align: center;
        color: {MUTED} !important;
        font-size: 0.75rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 1.1rem;
    }}
    .sidebar-divider {{
        border: none;
        border-top: 1px solid rgba(212,175,55,0.25);
        margin: 0.9rem 0;
    }}

    /* ---------- Hero header ---------- */
    .hero-header {{
        background: linear-gradient(120deg, {NAVY} 0%, {ROYAL_BLUE} 55%, {EMERALD} 130%);
        border-radius: 22px;
        padding: 2.1rem 2.4rem;
        margin-bottom: 1.6rem;
        box-shadow: 0 12px 40px rgba(0,0,0,0.45);
        border: 1px solid rgba(212,175,55,0.25);
        position: relative;
        overflow: hidden;
    }}
    .hero-header::after {{
        content: "";
        position: absolute;
        top: -60%; right: -10%;
        width: 320px; height: 320px;
        background: radial-gradient(circle, rgba(212,175,55,0.25) 0%, transparent 70%);
        border-radius: 50%;
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 800;
        color: {SOFT_WHITE};
        margin: 0;
        letter-spacing: 0.3px;
    }}
    .hero-subtitle {{
        font-size: 1.02rem;
        font-weight: 400;
        color: {GOLD_LIGHT};
        margin-top: 0.35rem;
        letter-spacing: 0.4px;
    }}

    .page-title {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {SOFT_WHITE};
        border-left: 5px solid {GOLD};
        padding-left: 0.75rem;
        margin: 0.4rem 0 1.1rem 0;
    }}

    /* ---------- KPI glass cards ---------- */
    .kpi-card {{
        background: rgba(255,255,255,0.055);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 20px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 8px 28px rgba(0,0,0,0.35);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border 0.25s ease;
        height: 100%;
        animation: fadeInUp 0.6s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-5px) scale(1.012);
        box-shadow: 0 16px 40px rgba(0,0,0,0.55);
        border: 1px solid rgba(212,175,55,0.55);
    }}
    .kpi-card.gold {{
        border: 1px solid rgba(212,175,55,0.55);
        background: linear-gradient(145deg, rgba(212,175,55,0.14), rgba(255,255,255,0.04));
    }}
    .kpi-card.danger {{
        border: 1px solid rgba(229,72,77,0.5);
        background: linear-gradient(145deg, rgba(229,72,77,0.14), rgba(255,255,255,0.04));
    }}
    .kpi-card.emerald {{
        border: 1px solid rgba(15,190,132,0.5);
        background: linear-gradient(145deg, rgba(15,190,132,0.14), rgba(255,255,255,0.04));
    }}
    .kpi-label {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: {MUTED};
        margin-bottom: 0.35rem;
        font-weight: 600;
    }}
    .kpi-value {{
        font-size: 1.85rem;
        font-weight: 800;
        color: {SOFT_WHITE};
        line-height: 1.15;
    }}
    .kpi-icon {{
        font-size: 1.4rem;
        margin-bottom: 0.2rem;
        display: block;
    }}
    .kpi-delta {{
        font-size: 0.78rem;
        color: {EMERALD_LIGHT};
        margin-top: 0.3rem;
        font-weight: 500;
    }}

    @keyframes fadeInUp {{
        from {{ opacity: 0; transform: translateY(14px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* ---------- Insight / panel cards ---------- */
    .insight-panel {{
        background: rgba(255,255,255,0.045);
        border-left: 4px solid {GOLD};
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.8rem;
        box-shadow: 0 6px 22px rgba(0,0,0,0.3);
    }}
    .insight-panel h4 {{
        margin-top: 0;
        color: {GOLD_LIGHT};
    }}
    .insight-panel ul {{
        margin-bottom: 0;
        padding-left: 1.1rem;
    }}
    .insight-panel li {{
        margin-bottom: 0.4rem;
        color: {SOFT_WHITE};
        opacity: 0.92;
    }}

    .warning-panel {{
        background: linear-gradient(120deg, rgba(229,72,77,0.16), rgba(255,255,255,0.03));
        border-left: 4px solid {DANGER};
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.8rem;
        box-shadow: 0 6px 22px rgba(0,0,0,0.3);
    }}
    .warning-panel h4 {{
        margin-top: 0;
        color: {DANGER_LIGHT};
    }}

    .recommend-panel {{
        background: linear-gradient(120deg, rgba(15,190,132,0.14), rgba(255,255,255,0.03));
        border-left: 4px solid {EMERALD};
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.8rem;
        box-shadow: 0 6px 22px rgba(0,0,0,0.3);
    }}
    .recommend-panel h4 {{ margin-top: 0; color: {EMERALD_LIGHT}; }}

    /* ---------- Section divider ---------- */
    .section-divider {{
        border: none;
        border-top: 1px solid rgba(255,255,255,0.09);
        margin: 1.6rem 0 1.2rem 0;
    }}

    /* ---------- Footer ---------- */
    .footer-box {{
        text-align: center;
        padding: 1.6rem 0 0.8rem 0;
        margin-top: 2.2rem;
        border-top: 1px solid rgba(212,175,55,0.25);
        color: {MUTED};
        font-size: 0.85rem;
    }}
    .footer-box b {{ color: {GOLD_LIGHT}; }}

    /* ---------- Dataframe styling ---------- */
    div[data-testid="stDataFrame"] {{
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.1);
    }}

    /* ---------- Buttons ---------- */
    .stButton>button {{
        background: linear-gradient(120deg, {ROYAL_BLUE}, {EMERALD});
        color: white;
        border-radius: 12px;
        border: none;
        font-weight: 600;
        padding: 0.5rem 1.1rem;
        transition: all 0.2s ease;
    }}
    .stButton>button:hover {{
        box-shadow: 0 6px 18px rgba(212,175,55,0.35);
        transform: translateY(-1px);
    }}

    /* Radio nav styling */
    div[role="radiogroup"] label {{
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 0.35rem 0.6rem;
        margin-bottom: 0.25rem;
        transition: background 0.2s ease;
    }}
    div[role="radiogroup"] label:hover {{
        background: rgba(212,175,55,0.14);
    }}
    </style>
    """, unsafe_allow_html=True)


def apply_chart_theme(fig, height=420, title=None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=SOFT_WHITE, family="Inter, sans-serif", size=13),
        colorway=CHART_COLORWAY,
        height=height,
        margin=dict(l=30, r=25, t=55, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=NAVY_LIGHT, font_color=SOFT_WHITE, font_size=12),
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=17, color=SOFT_WHITE)))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.1)")
    return fig


def kpi_card_html(label, value, icon="💠", variant="", delta=None):
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    cls = f"kpi-card {variant}".strip()
    return f"""
    <div class="{cls}">
        <span class="kpi-icon">{icon}</span>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """


def render_kpis(cards):
    """cards: list of dicts with label,value,icon,variant,delta"""
    cols = st.columns(len(cards))
    for c, card in zip(cols, cards):
        with c:
            st.markdown(
                kpi_card_html(
                    card.get("label", ""),
                    card.get("value", "—"),
                    card.get("icon", "💠"),
                    card.get("variant", ""),
                    card.get("delta"),
                ),
                unsafe_allow_html=True,
            )


def fmt_num(x, prefix="", suffix="", decimals=0):
    try:
        if pd.isna(x):
            return "N/A"
        if decimals == 0:
            return f"{prefix}{x:,.0f}{suffix}"
        return f"{prefix}{x:,.{decimals}f}{suffix}"
    except Exception:
        return "N/A"


# ==============================================================================
# COLUMN DETECTION HELPERS
# (dataset schemas vary — this makes the dashboard resilient to naming drift)
# ==============================================================================
COLUMN_CANDIDATES = {
    "customer_id": ["CustomerId", "CustomerID", "customer_id", "id", "ID"],
    "surname": ["Surname", "surname", "LastName"],
    "credit_score": ["CreditScore", "credit_score", "Credit_Score"],
    "geography": ["Geography", "geography", "Country", "country"],
    "gender": ["Gender", "gender", "Sex"],
    "age": ["Age", "age"],
    "tenure": ["Tenure", "tenure"],
    "balance": ["Balance", "balance", "AccountBalance"],
    "num_products": ["NumOfProducts", "NumProducts", "Products", "num_of_products", "NumberOfProducts"],
    "has_cr_card": ["HasCrCard", "HasCreditCard", "CreditCard", "has_cr_card"],
    "is_active": ["IsActiveMember", "IsActive", "ActiveMember", "is_active_member"],
    "salary": ["EstimatedSalary", "Salary", "estimated_salary", "AnnualSalary"],
    "churn": ["Exited", "Churn", "IsChurned", "churn", "Attrition"],
    "relationship_score": [
        "RelationshipScore", "Relationship_Score", "SatisfactionScore",
        "Satisfaction_Score", "RelationshipStrength", "Relationship_Strength",
    ],
}


def detect_columns(df):
    mapping = {}
    lower_cols = {c.lower(): c for c in df.columns}
    for key, candidates in COLUMN_CANDIDATES.items():
        found = None
        for cand in candidates:
            if cand in df.columns:
                found = cand
                break
            if cand.lower() in lower_cols:
                found = lower_cols[cand.lower()]
                break
        mapping[key] = found
    return mapping


# ==============================================================================
# DATA LOADING (CACHED)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_dataset(path):
    if not os.path.exists(path):
        return None, f"Dataset file not found: `{path}`"
    try:
        df = pd.read_csv(path)
        return df, None
    except Exception as e:
        return None, f"Could not read dataset: {e}"


@st.cache_data(show_spinner=False)
def load_feature_importance(path):
    if not os.path.exists(path):
        return None, f"Feature importance file not found: `{path}`"
    try:
        df = pd.read_csv(path)
        return df, None
    except Exception as e:
        return None, f"Could not read feature importance file: {e}"


@st.cache_data(show_spinner=False)
def load_kpi_summary(path):
    if not os.path.exists(path):
        return None, f"KPI summary file not found: `{path}`"
    try:
        df = pd.read_csv(path)
        return df, None
    except Exception as e:
        return None, f"Could not read KPI summary file: {e}"


@st.cache_resource(show_spinner=False)
def load_model(path):
    if not os.path.exists(path):
        return None, f"Model file not found: `{path}`"
    try:
        model = joblib.load(path)
        return model, None
    except Exception as e:
        return None, f"Could not load model: {e}"


# ==============================================================================
# LOAD EVERYTHING
# ==============================================================================
inject_css()

raw_df, df_err = load_dataset(DATA_PATH)
fi_df, fi_err = load_feature_importance(FEATURE_IMPORTANCE_PATH)
kpi_df, kpi_err = load_kpi_summary(KPI_SUMMARY_PATH)
model, model_err = load_model(MODEL_PATH)

if raw_df is None:
    st.error(f"🚫 {df_err}\n\nPlace `European_Bank_Cleaned.csv` in the same folder as `app.py` and reload.")
    st.stop()

COLS = detect_columns(raw_df)

# ==============================================================================
# SIDEBAR — LOGO + FILTERS
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🏦 BANK RETENTION AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Executive Intelligence Suite</div>', unsafe_allow_html=True)
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    st.markdown("### 🧭 Navigation")
    page = st.radio(
        "Go to",
        [
            "📊 Executive Overview",
            "⚡ Engagement Intelligence",
            "🧩 Product Utilization",
            "⚠️ Premium Risk Detector",
            "🤝 Relationship Strength",
            "🤖 ML Intelligence",
            "🗂️ Dataset Explorer",
        ],
        label_visibility="collapsed",
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown("### 🔎 Filters")

    if st.button("♻️ Reset Filters", use_container_width=True):
        for k in list(st.session_state.keys()):
            if k.startswith("filt_"):
                del st.session_state[k]
        st.rerun()

    geo_col = COLS["geography"]
    gender_col = COLS["gender"]
    age_col = COLS["age"]
    prod_col = COLS["num_products"]
    active_col = COLS["is_active"]
    card_col = COLS["has_cr_card"]
    churn_col = COLS["churn"]
    balance_col = COLS["balance"]
    salary_col = COLS["salary"]
    relationship_col = COLS["relationship_score"]

    # Geography
    if geo_col:
        geo_opts = sorted(raw_df[geo_col].dropna().unique().tolist())
        sel_geo = st.multiselect("Geography", geo_opts, default=geo_opts, key="filt_geo")
    else:
        sel_geo = None

    # Gender
    if gender_col:
        gender_opts = sorted(raw_df[gender_col].dropna().unique().tolist())
        sel_gender = st.multiselect("Gender", gender_opts, default=gender_opts, key="filt_gender")
    else:
        sel_gender = None

    # Age
    if age_col:
        age_min, age_max = int(raw_df[age_col].min()), int(raw_df[age_col].max())
        sel_age = st.slider("Age Range", age_min, age_max, (age_min, age_max), key="filt_age")
    else:
        sel_age = None

    # Products
    if prod_col:
        prod_opts = sorted(raw_df[prod_col].dropna().unique().tolist())
        sel_prod = st.multiselect("Number of Products", prod_opts, default=prod_opts, key="filt_prod")
    else:
        sel_prod = None

    # Active member
    if active_col:
        active_opts = sorted(raw_df[active_col].dropna().unique().tolist())
        active_labels = {v: ("Active" if v in [1, "1", True, "Yes", "yes"] else "Inactive") for v in active_opts}
        sel_active_labels = st.multiselect(
            "Active Member", list(active_labels.values()) and sorted(set(active_labels.values())),
            default=sorted(set(active_labels.values())), key="filt_active"
        )
    else:
        sel_active_labels = None
        active_labels = {}

    # Credit card holder
    if card_col:
        card_opts = sorted(raw_df[card_col].dropna().unique().tolist())
        card_labels = {v: ("Has Card" if v in [1, "1", True, "Yes", "yes"] else "No Card") for v in card_opts}
        sel_card_labels = st.multiselect(
            "Credit Card Holder", sorted(set(card_labels.values())),
            default=sorted(set(card_labels.values())), key="filt_card"
        )
    else:
        sel_card_labels = None
        card_labels = {}

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.caption(f"Loaded rows: **{len(raw_df):,}**")
    st.caption("© 2026 Bank Retention AI Suite")


# ==============================================================================
# APPLY FILTERS
# ==============================================================================
df = raw_df.copy()

if geo_col and sel_geo is not None:
    df = df[df[geo_col].isin(sel_geo)]
if gender_col and sel_gender is not None:
    df = df[df[gender_col].isin(sel_gender)]
if age_col and sel_age is not None:
    df = df[(df[age_col] >= sel_age[0]) & (df[age_col] <= sel_age[1])]
if prod_col and sel_prod is not None:
    df = df[df[prod_col].isin(sel_prod)]
if active_col and sel_active_labels is not None:
    df = df[df[active_col].map(active_labels).isin(sel_active_labels)]
if card_col and sel_card_labels is not None:
    df = df[df[card_col].map(card_labels).isin(sel_card_labels)]

if df.empty:
    st.warning("⚠️ No records match the current filter selection. Please broaden your filters.")
    st.stop()


def is_active_flag(series):
    return series.isin([1, "1", True, "Yes", "yes"])


def is_churn_flag(series):
    return series.isin([1, "1", True, "Yes", "yes"])


# ==============================================================================
# HERO HEADER
# ==============================================================================
st.markdown(f"""
<div class="hero-header">
    <div class="hero-title">Customer Engagement & Product Utilization Analytics for Retention Strategy</div>
    <div class="hero-subtitle">Executive Banking Intelligence Dashboard for Customer Retention</div>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# ==============================================================================
def page_executive_overview():
    st.markdown('<div class="page-title">📊 Executive Overview</div>', unsafe_allow_html=True)

    total_customers = len(df)
    if churn_col:
        churn_flags = is_churn_flag(df[churn_col])
        churned = int(churn_flags.sum())
        retained = total_customers - churned
        churn_rate = (churned / total_customers * 100) if total_customers else 0
    else:
        churned = retained = 0
        churn_rate = np.nan

    avg_balance = df[balance_col].mean() if balance_col else np.nan
    avg_products = df[prod_col].mean() if prod_col else np.nan

    cards = [
        {"label": "Total Customers", "value": fmt_num(total_customers), "icon": "👥", "variant": ""},
        {"label": "Retained Customers", "value": fmt_num(retained), "icon": "✅", "variant": "emerald"},
        {"label": "Churned Customers", "value": fmt_num(churned), "icon": "🚨", "variant": "danger"},
        {"label": "Churn Rate", "value": fmt_num(churn_rate, suffix="%", decimals=1), "icon": "📉", "variant": "danger"},
        {"label": "Avg. Balance", "value": fmt_num(avg_balance, prefix="€", decimals=0), "icon": "💰", "variant": "gold"},
        {"label": "Avg. Products", "value": fmt_num(avg_products, decimals=2), "icon": "🧩", "variant": ""},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if churn_col:
            counts = pd.Series({"Retained": retained, "Churned": churned})
            fig = go.Figure(go.Bar(
                x=counts.values, y=counts.index, orientation="h",
                marker=dict(
                    color=[EMERALD, DANGER],
                    line=dict(width=0),
                ),
                text=[f"{v:,}" for v in counts.values],
                textposition="outside",
            ))
            fig = apply_chart_theme(fig, height=360, title="Retention vs Churn")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found in dataset.")

    with c2:
        if geo_col:
            geo_counts = df[geo_col].value_counts().reset_index()
            geo_counts.columns = ["Geography", "Customers"]
            fig = px.pie(geo_counts, names="Geography", values="Customers", hole=0.55,
                         color_discrete_sequence=CHART_COLORWAY)
            fig = apply_chart_theme(fig, height=360, title="Geography Distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Geography column not found in dataset.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        if age_col:
            fig = px.histogram(df, x=age_col, nbins=30, color_discrete_sequence=[ROYAL_BLUE_LIGHT])
            fig = apply_chart_theme(fig, height=340, title="Customer Age Distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Age column not found in dataset.")
    with c4:
        if balance_col:
            fig = px.histogram(df, x=balance_col, nbins=30, color_discrete_sequence=[GOLD])
            fig = apply_chart_theme(fig, height=340, title="Balance Distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Balance column not found in dataset.")

    # Executive insights (auto-generated from filtered data)
    insights = []
    if churn_col:
        insights.append(f"The current filtered segment shows a churn rate of <b>{churn_rate:.1f}%</b>, "
                         f"representing <b>{churned:,}</b> customers at risk of attrition out of "
                         f"<b>{total_customers:,}</b> total customers.")
    if geo_col and churn_col:
        geo_churn = df.groupby(geo_col)[churn_col].apply(lambda s: is_churn_flag(s).mean() * 100)
        if not geo_churn.empty:
            worst_geo = geo_churn.idxmax()
            insights.append(f"<b>{worst_geo}</b> shows the highest churn concentration at "
                             f"<b>{geo_churn.max():.1f}%</b>, suggesting a priority region for retention campaigns.")
    if balance_col and churn_col:
        med_bal = df[balance_col].median()
        insights.append(f"Median customer balance stands at <b>€{med_bal:,.0f}</b>, providing a useful "
                         f"threshold for identifying high-value, premium customer segments.")
    if not insights:
        insights.append("Insufficient columns detected to generate automated insights for this segment.")

    st.markdown(f"""
    <div class="insight-panel">
        <h4>💡 Executive Insight Panel</h4>
        <ul>{"".join(f"<li>{i}</li>" for i in insights[:3])}</ul>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 2 — ENGAGEMENT INTELLIGENCE
# ==============================================================================
def page_engagement():
    st.markdown('<div class="page-title">⚡ Customer Engagement Intelligence</div>', unsafe_allow_html=True)

    if not active_col:
        st.warning("Active member column not found — engagement analytics unavailable.")
        return

    active_mask = is_active_flag(df[active_col])
    active_n = int(active_mask.sum())
    inactive_n = len(df) - active_n
    active_pct = (active_n / len(df) * 100) if len(df) else 0

    if churn_col:
        churn_mask = is_churn_flag(df[churn_col])
        active_retention = 100 - (churn_mask[active_mask].mean() * 100 if active_n else 0)
        inactive_retention = 100 - (churn_mask[~active_mask].mean() * 100 if inactive_n else 0)
        engagement_ratio = active_retention / inactive_retention if inactive_retention else np.nan
    else:
        active_retention = inactive_retention = engagement_ratio = np.nan

    cards = [
        {"label": "Active Members", "value": fmt_num(active_n), "icon": "🟢", "variant": "emerald"},
        {"label": "Inactive Members", "value": fmt_num(inactive_n), "icon": "🔴", "variant": "danger"},
        {"label": "Active Member %", "value": fmt_num(active_pct, suffix="%", decimals=1), "icon": "📈", "variant": "gold"},
        {"label": "Engagement Retention Ratio", "value": fmt_num(engagement_ratio, decimals=2) + "x" if not pd.isna(engagement_ratio) else "N/A", "icon": "🔗", "variant": ""},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if churn_col:
            plot_df = df.copy()
            plot_df["_active_label"] = active_mask.map({True: "Active", False: "Inactive"})
            plot_df["_churn_label"] = churn_mask.map({True: "Churned", False: "Retained"})
            grouped = plot_df.groupby(["_active_label", "_churn_label"]).size().reset_index(name="Count")
            fig = px.bar(grouped, x="_active_label", y="Count", color="_churn_label", barmode="group",
                         color_discrete_map={"Churned": DANGER, "Retained": EMERALD},
                         labels={"_active_label": "Membership Status", "_churn_label": "Outcome"})
            fig = apply_chart_theme(fig, height=380, title="Engagement vs Churn")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found — cannot compare engagement vs churn.")

    with c2:
        if churn_col:
            rates = pd.DataFrame({
                "Segment": ["Active", "Inactive"],
                "Churn Rate": [churn_mask[active_mask].mean() * 100 if active_n else 0,
                                churn_mask[~active_mask].mean() * 100 if inactive_n else 0]
            })
            fig = px.bar(rates, x="Segment", y="Churn Rate", color="Segment",
                         color_discrete_sequence=[EMERALD, DANGER], text_auto=".1f")
            fig = apply_chart_theme(fig, height=380, title="Churn Rate by Engagement")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=active_pct,
        number={"suffix": "%", "font": {"color": SOFT_WHITE, "size": 34}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": SOFT_WHITE},
            "bar": {"color": GOLD},
            "bgcolor": "rgba(255,255,255,0.03)",
            "borderwidth": 1,
            "bordercolor": "rgba(255,255,255,0.2)",
            "steps": [
                {"range": [0, 40], "color": "rgba(229,72,77,0.35)"},
                {"range": [40, 70], "color": "rgba(212,175,55,0.35)"},
                {"range": [70, 100], "color": "rgba(15,190,132,0.35)"},
            ],
        },
        title={"text": "Active Member Percentage", "font": {"color": SOFT_WHITE, "size": 16}},
    ))
    fig = apply_chart_theme(fig, height=320)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <div class="insight-panel">
        <h4>💡 Why Engagement Drives Retention</h4>
        <ul>
            <li>Active members interact more frequently with banking products and services, deepening
            behavioral loyalty and increasing switching costs.</li>
            <li>Inactive members typically show weaker emotional and financial ties to the bank, making
            them significantly more susceptible to competitor offers.</li>
            <li>Reactivation campaigns (personalized offers, mobile app nudges, relationship manager
            outreach) targeting inactive-but-valuable customers can materially reduce churn.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 3 — PRODUCT UTILIZATION INTELLIGENCE
# ==============================================================================
def page_product():
    st.markdown('<div class="page-title">🧩 Product Adoption & Loyalty</div>', unsafe_allow_html=True)

    if not prod_col:
        st.warning("Number of products column not found — product analytics unavailable.")
        return

    prod_index = df[prod_col].mean()
    single_mask = df[prod_col] == 1
    multi_mask = df[prod_col] > 1

    cards = [
        {"label": "Product Depth Index", "value": fmt_num(prod_index, decimals=2), "icon": "🧮", "variant": "gold"},
        {"label": "Single-Product Customers", "value": fmt_num(single_mask.sum()), "icon": "1️⃣", "variant": ""},
        {"label": "Multi-Product Customers", "value": fmt_num(multi_mask.sum()), "icon": "🧩", "variant": "emerald"},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        counts = df[prod_col].value_counts().sort_index().reset_index()
        counts.columns = ["Products", "Customers"]
        fig = px.bar(counts, x="Products", y="Customers", color="Customers",
                     color_continuous_scale=[ROYAL_BLUE, GOLD])
        fig = apply_chart_theme(fig, height=380, title="Product Count Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        if churn_col:
            churn_by_prod = df.groupby(prod_col)[churn_col].apply(lambda s: is_churn_flag(s).mean() * 100).reset_index()
            churn_by_prod.columns = ["Products", "Churn Rate"]
            fig = px.line(churn_by_prod, x="Products", y="Churn Rate", markers=True,
                          color_discrete_sequence=[DANGER_LIGHT])
            fig = apply_chart_theme(fig, height=380, title="Churn by Number of Products")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        if churn_col:
            seg_df = pd.DataFrame({
                "Segment": ["Single Product", "Multi Product"],
                "Retention Rate": [
                    100 - is_churn_flag(df.loc[single_mask, churn_col]).mean() * 100 if single_mask.any() else 0,
                    100 - is_churn_flag(df.loc[multi_mask, churn_col]).mean() * 100 if multi_mask.any() else 0,
                ]
            })
            fig = px.bar(seg_df, x="Segment", y="Retention Rate", color="Segment",
                         color_discrete_sequence=[ROYAL_BLUE_LIGHT, EMERALD], text_auto=".1f")
            fig = apply_chart_theme(fig, height=360, title="Single vs Multi Product — Retention")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found.")

    with c4:
        if geo_col:
            mix = pd.crosstab(df[geo_col], df[prod_col])
            fig = px.imshow(mix, text_auto=True, color_continuous_scale=[NAVY, ROYAL_BLUE, GOLD],
                             aspect="auto", labels=dict(x="Number of Products", y="Geography", color="Customers"))
            fig = apply_chart_theme(fig, height=360, title="Product Mix Heatmap")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Geography column not found — product mix heatmap unavailable.")

    single_pct = single_mask.mean() * 100 if len(df) else 0
    st.markdown(f"""
    <div class="recommend-panel">
        <h4>🎯 Strategic Recommendation Panel</h4>
        <ul>
            <li><b>Cross-sell Opportunity:</b> {single_pct:.1f}% of customers hold only a single product —
            a strong pool for cross-selling savings, credit card, or investment products to deepen the relationship.</li>
            <li><b>Upsell Opportunity:</b> Customers with 2 products show measurably lower churn than
            single-product holders — prioritize upgrade paths (premium accounts, wealth products) for this segment.</li>
            <li><b>Bundling Insight:</b> Consider relationship-priced bundles (e.g., current account + credit
            card + insurance) to accelerate multi-product adoption and reinforce switching barriers.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 4 — PREMIUM CUSTOMER RISK DETECTOR
# ==============================================================================
def page_risk():
    st.markdown('<div class="page-title">⚠️ Premium Customer Risk Detector</div>', unsafe_allow_html=True)

    if not balance_col or not active_col:
        st.warning("Balance and/or active member columns not found — risk detector unavailable.")
        return

    median_balance = df[balance_col].median()
    at_risk = df[(df[balance_col] >= median_balance) & (~is_active_flag(df[active_col]))].copy()

    avg_bal = at_risk[balance_col].mean() if not at_risk.empty else np.nan
    avg_sal = at_risk[salary_col].mean() if salary_col and not at_risk.empty else np.nan
    if churn_col and not at_risk.empty:
        risk_churn_rate = is_churn_flag(at_risk[churn_col]).mean() * 100
    else:
        risk_churn_rate = np.nan

    cards = [
        {"label": "At-Risk Premium Customers", "value": fmt_num(len(at_risk)), "icon": "🚨", "variant": "danger"},
        {"label": "Average Balance", "value": fmt_num(avg_bal, prefix="€"), "icon": "💰", "variant": "gold"},
        {"label": "Average Salary", "value": fmt_num(avg_sal, prefix="€"), "icon": "💼", "variant": ""},
        {"label": "Churn Rate (Segment)", "value": fmt_num(risk_churn_rate, suffix="%", decimals=1), "icon": "📉", "variant": "danger"},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="warning-panel">
        <h4>⚠ Executive Retention Priority</h4>
        <p style="margin-bottom:0;">These are high-value customers (balance at or above the median) who are
        currently <b>disengaged</b> from the bank. They represent the highest-value retention risk on the
        book and should be prioritized for relationship manager outreach, personalized offers, and
        proactive engagement campaigns.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    if at_risk.empty:
        st.info("No customers currently match the premium at-risk criteria for this filter selection.")
        return

    search_term = st.text_input("🔍 Search at-risk customers (by any field)", "")
    sort_desc = st.checkbox("Sort by Balance (High → Low)", value=True)

    display_df = at_risk.sort_values(balance_col, ascending=not sort_desc)

    if search_term:
        mask = display_df.astype(str).apply(lambda row: row.str.contains(search_term, case=False, na=False)).any(axis=1)
        display_df = display_df[mask]

    def highlight_high_risk(row):
        styles = [""] * len(row)
        try:
            if balance_col in row.index and row[balance_col] >= median_balance:
                styles = ["background-color: rgba(229,72,77,0.18)"] * len(row)
        except Exception:
            pass
        return styles

    st.dataframe(
        display_df.style.apply(highlight_high_risk, axis=1),
        use_container_width=True,
        height=420,
    )

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download At-Risk Customer List (CSV)",
        data=csv_bytes,
        file_name="premium_at_risk_customers.csv",
        mime="text/csv",
    )


# ==============================================================================
# PAGE 5 — RELATIONSHIP STRENGTH ANALYTICS
# ==============================================================================
def page_relationship():
    st.markdown('<div class="page-title">🤝 Relationship Strength Analytics</div>', unsafe_allow_html=True)

    rel_col = relationship_col
    if not rel_col:
        # Fallback: derive a proxy relationship score from products + tenure + active status
        components = []
        if prod_col:
            components.append(df[prod_col].fillna(0))
        if COLS["tenure"]:
            components.append(df[COLS["tenure"]].fillna(0) / (df[COLS["tenure"]].max() or 1) * 3)
        if active_col:
            components.append(is_active_flag(df[active_col]).astype(int) * 2)
        if components:
            df["_derived_relationship_score"] = sum(components)
            rel_col = "_derived_relationship_score"
            st.caption("ℹ️ No explicit relationship score column found — using a derived proxy score "
                       "(products + tenure + activity).")
        else:
            st.warning("No suitable columns found to compute relationship strength.")
            return

    rel_index = df[rel_col].mean()
    q1, q2 = df[rel_col].quantile([0.33, 0.66])

    def bucket(v):
        if v <= q1:
            return "Weak"
        elif v <= q2:
            return "Moderate"
        return "Strong"

    df["_rel_bucket"] = df[rel_col].apply(bucket)
    bucket_counts = df["_rel_bucket"].value_counts()

    cards = [
        {"label": "Relationship Strength Index", "value": fmt_num(rel_index, decimals=2), "icon": "🤝", "variant": "gold"},
        {"label": "Strong Relationships", "value": fmt_num(bucket_counts.get("Strong", 0)), "icon": "💎", "variant": "emerald"},
        {"label": "Moderate Relationships", "value": fmt_num(bucket_counts.get("Moderate", 0)), "icon": "🔶", "variant": ""},
        {"label": "Weak Relationships", "value": fmt_num(bucket_counts.get("Weak", 0)), "icon": "⚠️", "variant": "danger"},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(names=bucket_counts.index, values=bucket_counts.values, hole=0.55,
                     color=bucket_counts.index,
                     color_discrete_map={"Strong": EMERALD, "Moderate": GOLD, "Weak": DANGER})
        fig = apply_chart_theme(fig, height=380, title="Relationship Strength Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        if churn_col:
            churn_by_bucket = df.groupby("_rel_bucket")[churn_col].apply(lambda s: is_churn_flag(s).mean() * 100)
            churn_by_bucket = churn_by_bucket.reindex(["Weak", "Moderate", "Strong"]).reset_index()
            churn_by_bucket.columns = ["Relationship Strength", "Churn Rate"]
            fig = px.bar(churn_by_bucket, x="Relationship Strength", y="Churn Rate",
                         color="Relationship Strength",
                         color_discrete_map={"Strong": EMERALD, "Moderate": GOLD, "Weak": DANGER},
                         text_auto=".1f")
            fig = apply_chart_theme(fig, height=380, title="Churn by Relationship Strength")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Churn column not found.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    pyramid = bucket_counts.reindex(["Strong", "Moderate", "Weak"]).fillna(0)
    fig = go.Figure(go.Funnel(
        y=pyramid.index, x=pyramid.values,
        marker={"color": [EMERALD, GOLD, DANGER]},
        textinfo="value+percent total",
    ))
    fig = apply_chart_theme(fig, height=380, title="Customer Relationship Pyramid")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <div class="insight-panel">
        <h4>💡 Executive Interpretation</h4>
        <ul>
            <li><b>Strong relationships</b> ({bucket_counts.get('Strong', 0):,} customers) represent the bank's
            most loyal, deeply engaged segment — ideal candidates for premium services and advocacy programs.</li>
            <li><b>Moderate relationships</b> ({bucket_counts.get('Moderate', 0):,} customers) are stable but
            have room to deepen — targeted engagement can convert them into strong relationships.</li>
            <li><b>Weak relationships</b> ({bucket_counts.get('Weak', 0):,} customers) carry the highest churn
            exposure and require immediate relationship-building intervention.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 6 — MACHINE LEARNING INTELLIGENCE
# ==============================================================================
def build_model_features(data, model):
    """Best-effort alignment of dataframe columns to the model's expected features."""
    X = data.copy()

    # One-hot encode common categorical columns if present
    cat_cols = [c for c in [geo_col, gender_col] if c and c in X.columns]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=False)

    # Drop obvious identifier / label columns
    drop_cols = [c for c in [COLS["customer_id"], COLS["surname"], churn_col] if c and c in X.columns]
    X = X.drop(columns=drop_cols, errors="ignore")

    if hasattr(model, "feature_names_in_"):
        required = list(model.feature_names_in_)
        for col in required:
            if col not in X.columns:
                X[col] = 0
        X = X[required]
    else:
        X = X.select_dtypes(include=[np.number])

    return X


def page_ml():
    st.markdown('<div class="page-title">🤖 Machine Learning Intelligence</div>', unsafe_allow_html=True)

    if model is None:
        st.warning(f"⚠️ {model_err}")
        return

    preds = None
    probs = None
    y_true = None

    if churn_col:
        y_true = is_churn_flag(df[churn_col]).astype(int)

    try:
        X = build_model_features(df, model)
        preds = model.predict(X)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[:, 1]
    except Exception as e:
        st.info(f"ℹ️ Live predictions on the filtered dataset could not be generated ({e}). "
                f"Showing feature importance and stored KPI metrics only.")

    # ---- Metrics ----
    accuracy = precision = recall = f1 = np.nan
    if preds is not None and y_true is not None:
        try:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            accuracy = accuracy_score(y_true, preds) * 100
            precision = precision_score(y_true, preds, zero_division=0) * 100
            recall = recall_score(y_true, preds, zero_division=0) * 100
            f1 = f1_score(y_true, preds, zero_division=0) * 100
        except Exception:
            pass

    # Fallback to kpi_summary.csv if metrics are unavailable
    if pd.isna(accuracy) and kpi_df is not None:
        try:
            lookup = kpi_df.set_index(kpi_df.columns[0])[kpi_df.columns[1]].to_dict()
            accuracy = float(lookup.get("Accuracy", lookup.get("accuracy", np.nan)))
            precision = float(lookup.get("Precision", lookup.get("precision", np.nan)))
            recall = float(lookup.get("Recall", lookup.get("recall", np.nan)))
            f1 = float(lookup.get("F1 Score", lookup.get("f1_score", lookup.get("F1", np.nan))))
        except Exception:
            pass

    cards = [
        {"label": "Accuracy", "value": fmt_num(accuracy, suffix="%", decimals=1), "icon": "🎯", "variant": "gold"},
        {"label": "Precision", "value": fmt_num(precision, suffix="%", decimals=1), "icon": "📌", "variant": ""},
        {"label": "Recall", "value": fmt_num(recall, suffix="%", decimals=1), "icon": "🔁", "variant": ""},
        {"label": "F1 Score", "value": fmt_num(f1, suffix="%", decimals=1), "icon": "⚖️", "variant": "emerald"},
    ]
    render_kpis(cards)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if fi_df is not None and not fi_df.empty:
            fcol = fi_df.columns[0]
            icol = fi_df.columns[1] if len(fi_df.columns) > 1 else fi_df.columns[0]
            fi_sorted = fi_df.sort_values(icol, ascending=True).tail(15)
            fig = px.bar(fi_sorted, x=icol, y=fcol, orientation="h",
                         color=icol, color_continuous_scale=[ROYAL_BLUE, GOLD])
            fig = apply_chart_theme(fig, height=420, title="Feature Importance")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"⚠️ {fi_err or 'Feature importance data unavailable.'}")

    with c2:
        if preds is not None and y_true is not None:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_true, preds)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale=[NAVY, ROYAL_BLUE, GOLD],
                             labels=dict(x="Predicted", y="Actual", color="Count"),
                             x=["Retained", "Churned"], y=["Retained", "Churned"])
            fig = apply_chart_theme(fig, height=420, title="Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Confusion matrix unavailable — predictions could not be generated.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        if probs is not None and y_true is not None:
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = auc(fpr, tpr)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=GOLD, width=3),
                                      name=f"ROC (AUC = {roc_auc:.2f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                      line=dict(color=MUTED, dash="dash"), name="Random"))
            fig = apply_chart_theme(fig, height=380, title="ROC Curve")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("ROC curve unavailable — probability scores could not be generated.")

    with c4:
        if probs is not None:
            fig = px.histogram(x=probs, nbins=30, color_discrete_sequence=[ROYAL_BLUE_LIGHT],
                               labels={"x": "Predicted Churn Probability"})
            fig = apply_chart_theme(fig, height=380, title="Churn Probability Distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Probability distribution unavailable.")

    top_features_text = ""
    if fi_df is not None and not fi_df.empty:
        fcol = fi_df.columns[0]
        icol = fi_df.columns[1] if len(fi_df.columns) > 1 else fi_df.columns[0]
        top3 = fi_df.sort_values(icol, ascending=False).head(3)[fcol].tolist()
        top_features_text = ", ".join([f"<b>{f}</b>" for f in top3])

    st.markdown(f"""
    <div class="insight-panel">
        <h4>🧠 Business Interpretation of the AI Model</h4>
        <ul>
            <li>{"The strongest churn predictors are " + top_features_text + ", indicating these customer attributes most strongly signal attrition risk." if top_features_text else "Feature importance data was not available to interpret model drivers."}</li>
            <li>Customers scoring high on these predictive factors should be flagged for proactive retention
            outreach before they reach a critical risk threshold.</li>
            <li>The model's precision and recall balance (summarized above) should guide how aggressively
            the bank targets predicted at-risk customers — higher recall favors broader outreach, higher
            precision favors more targeted, cost-efficient campaigns.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 7 — EXECUTIVE DATASET EXPLORER
# ==============================================================================
def page_explorer():
    st.markdown('<div class="page-title">🗂️ Executive Dataset Explorer</div>', unsafe_allow_html=True)

    st.markdown("#### Interactive Dataset")
    st.dataframe(df, use_container_width=True, height=380)

    with st.expander("📋 Column Information", expanded=False):
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null Count": [df[c].notna().sum() for c in df.columns],
            "Unique Values": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(info_df, use_container_width=True)

    with st.expander("📈 Descriptive Statistics", expanded=False):
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    with st.expander("🧹 Missing Value Summary", expanded=False):
        missing = df.isna().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
        missing_df = missing_df[missing_df["Missing Count"] > 0]
        if missing_df.empty:
            st.success("✅ No missing values detected in the filtered dataset.")
        else:
            st.dataframe(missing_df, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_bank_dataset.csv",
        mime="text/csv",
    )


# ==============================================================================
# ROUTER
# ==============================================================================
PAGE_ROUTER = {
    "📊 Executive Overview": page_executive_overview,
    "⚡ Engagement Intelligence": page_engagement,
    "🧩 Product Utilization": page_product,
    "⚠️ Premium Risk Detector": page_risk,
    "🤝 Relationship Strength": page_relationship,
    "🤖 ML Intelligence": page_ml,
    "🗂️ Dataset Explorer": page_explorer,
}

PAGE_ROUTER[page]()

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown(f"""
<div class="footer-box">
    <b>Customer Engagement & Product Utilization Analytics for Retention Strategy</b><br>
    Built with Streamlit • Plotly • Scikit-learn<br>
    Author: <b>Maria Oliviya A</b>
</div>
""", unsafe_allow_html=True)
