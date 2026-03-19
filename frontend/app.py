"""
app.py — FloodIQ Streamlit Frontend
-------------------------------------
Interactive dashboard for flood readiness intelligence:
  • City selector with choropleth map
  • Ward-level readiness score table & bar chart
  • Causal driver analysis
  • Intervention ROI comparison
  • PDF report download
"""

import io
import logging
from pathlib import Path
from typing import Optional

import folium
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from streamlit_folium import st_folium

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="FloodIQ | Flood Readiness Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .metric-card {
    background: linear-gradient(135deg, #1A56DB 0%, #1C64F2 100%);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    color: white;
    margin-bottom: 1rem;
  }
  .metric-value { font-size: 2.5rem; font-weight: 700; }
  .metric-label { font-size: 0.9rem; opacity: 0.85; }

  .risk-high  { color: #E02424; font-weight: 600; }
  .risk-med   { color: #FF5A1F; font-weight: 600; }
  .risk-low   { color: #057A55; font-weight: 600; }

  section[data-testid="stSidebar"] { background-color: #111928; }
  section[data-testid="stSidebar"] * { color: #F9FAFB !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/180x60/1A56DB/FFFFFF?text=FloodIQ", width=180)
    st.markdown("## ⚙️ Configuration")
    city = st.selectbox("Select City", ["Mumbai", "Chennai", "Bengaluru"])
    budget = st.slider("Budget Available (₹ Crore)", min_value=10, max_value=500, value=100, step=10)
    st.markdown("---")
    run_ingest = st.button("🔄 Refresh Data (Ingest)")
    generate_pdf = st.button("📄 Download PDF Report")
    st.markdown("---")
    st.markdown("**FloodIQ v0.1**  \nAI-driven climate resilience for Indian cities.")

if run_ingest:
    with st.spinner("Triggering data ingestion pipeline..."):
        try:
            resp = requests.post(f"{API_BASE}/ingest", timeout=10)
            st.success("Ingestion started in background!" if resp.ok else f"Error: {resp.text}")
        except requests.exceptions.ConnectionError:
            st.warning("⚠️ API not reachable — showing demo data.")


# ── Demo data (used when API is unavailable) ─────────────────────────────────
DEMO_WARDS = pd.DataFrame({
    "ward_id": [f"W{i:02d}" for i in range(1, 13)],
    "readiness_score": [72, 45, 88, 31, 55, 68, 92, 40, 63, 77, 22, 58],
    "drainage_coverage_pct": [65, 40, 80, 25, 50, 60, 85, 35, 55, 70, 18, 52],
    "pump_count": [5, 2, 8, 1, 3, 4, 9, 2, 4, 6, 1, 3],
})

DEMO_ROI = pd.DataFrame({
    "intervention": ["pump_count", "drainage_coverage", "early_warning_lag"],
    "description": ["Install pump station", "Expand drainage by 1%", "Reduce warning lag 1hr"],
    "cost_cr": [2.5, 15.0, 0.8],
    "damage_reduction_cr": [12.0, 45.0, 3.5],
    "roi_pct": [380.0, 200.0, 337.5],
    "bcr": [4.8, 3.0, 4.4],
})


# ── Header ────────────────────────────────────────────────────────────────────
st.title(f"🌊 FloodIQ — {city} Readiness Dashboard")
st.caption("Real-time AI-driven flood readiness intelligence and intervention analysis.")

wards_df = DEMO_WARDS.copy()
roi_df = DEMO_ROI.copy()
avg_score = wards_df["readiness_score"].mean()
high_risk = (wards_df["readiness_score"] < 40).sum()
low_risk = (wards_df["readiness_score"] >= 65).sum()


# ── KPI row ───────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-value">{avg_score:.0f}</div>
      <div class="metric-label">City Readiness Score (avg)</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card" style="background:linear-gradient(135deg,#E02424,#C81E1E)">
      <div class="metric-value">{high_risk}</div>
      <div class="metric-label">High-Risk Wards (score &lt; 40)</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-card" style="background:linear-gradient(135deg,#057A55,#046C4E)">
      <div class="metric-value">{low_risk}</div>
      <div class="metric-label">Low-Risk Wards (score ≥ 65)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Map + Ward Table ──────────────────────────────────────────────────────────
map_col, table_col = st.columns([1.4, 1])

CITY_COORDS = {"Mumbai": [19.076, 72.877], "Chennai": [13.082, 80.270], "Bengaluru": [12.971, 77.594]}

with map_col:
    st.subheader("🗺️ Ward Risk Map")
    m = folium.Map(location=CITY_COORDS[city], zoom_start=11, tiles="CartoDB positron")
    # Placeholder ward markers
    for _, row in wards_df.iterrows():
        lat = CITY_COORDS[city][0] + (pd.util.hash_pandas_object(pd.Series([row["ward_id"]])).values[0] % 100 - 50) / 5000
        lon = CITY_COORDS[city][1] + (pd.util.hash_pandas_object(pd.Series([row["ward_id"] + "x"])).values[0] % 100 - 50) / 5000
        colour = "#E02424" if row["readiness_score"] < 40 else ("#FF5A1F" if row["readiness_score"] < 65 else "#057A55")
        folium.CircleMarker(
            location=[lat, lon],
            radius=10,
            color=colour,
            fill=True,
            fill_opacity=0.8,
            tooltip=f"{row['ward_id']}: {row['readiness_score']:.0f}",
        ).add_to(m)
    st_folium(m, width=520, height=380)

with table_col:
    st.subheader("📋 Ward Readiness Scores")

    def risk_label(s):
        if s < 40:
            return "🔴 High"
        if s < 65:
            return "🟠 Medium"
        return "🟢 Low"

    display_df = wards_df[["ward_id", "readiness_score"]].copy()
    display_df["risk_level"] = display_df["readiness_score"].apply(risk_label)
    display_df.columns = ["Ward", "Score", "Risk Level"]
    st.dataframe(display_df.set_index("Ward"), use_container_width=True, height=350)

st.markdown("---")

# ── Readiness bar chart ───────────────────────────────────────────────────────
st.subheader("📊 Readiness Score Distribution")
fig_bar = px.bar(
    wards_df.sort_values("readiness_score"),
    x="ward_id",
    y="readiness_score",
    color="readiness_score",
    color_continuous_scale=["#E02424", "#FF5A1F", "#057A55"],
    range_color=[0, 100],
    labels={"readiness_score": "Readiness Score", "ward_id": "Ward"},
    height=320,
)
fig_bar.update_layout(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    coloraxis_showscale=False,
)
fig_bar.add_hline(y=40, line_dash="dash", line_color="#E02424", annotation_text="High Risk Threshold")
fig_bar.add_hline(y=65, line_dash="dash", line_color="#057A55", annotation_text="Low Risk Threshold")
st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ── ROI Analysis ──────────────────────────────────────────────────────────────
st.subheader("💰 Intervention ROI Analysis")
roi_col1, roi_col2 = st.columns(2)

with roi_col1:
    fig_roi = px.bar(
        roi_df.sort_values("roi_pct"),
        x="roi_pct",
        y="description",
        orientation="h",
        color="roi_pct",
        color_continuous_scale=["#1C64F2", "#057A55"],
        labels={"roi_pct": "ROI %", "description": "Intervention"},
        height=280,
        title="Return on Investment (%)",
    )
    fig_roi.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
    st.plotly_chart(fig_roi, use_container_width=True)

with roi_col2:
    fig_bcr = go.Figure(go.Bar(
        x=roi_df["bcr"],
        y=roi_df["description"],
        orientation="h",
        marker_color=["#1A56DB", "#057A55", "#FF5A1F"],
    ))
    fig_bcr.update_layout(
        title="Benefit-Cost Ratio",
        xaxis_title="BCR",
        yaxis_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
    )
    st.plotly_chart(fig_bcr, use_container_width=True)

st.dataframe(roi_df[["description", "cost_cr", "damage_reduction_cr", "roi_pct", "bcr"]].rename(columns={
    "description": "Intervention", "cost_cr": "Cost (₹ Cr)", "damage_reduction_cr": "Damage Saved (₹ Cr)",
    "roi_pct": "ROI %", "bcr": "BCR",
}), use_container_width=True)

# ── PDF Download ──────────────────────────────────────────────────────────────
if generate_pdf:
    with st.spinner("Generating PDF report..."):
        try:
            from reports.pdf_generator import generate_report
            import tempfile, shutil
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "report.pdf"
                generate_report(city=city, ward_df=wards_df, roi_df=roi_df, output_path=out)
                pdf_bytes = out.read_bytes()
            st.download_button("⬇️ Download PDF", data=pdf_bytes, file_name=f"FloodIQ_{city}.pdf", mime="application/pdf")
        except Exception as e:
            st.error(f"PDF generation failed: {e}")
