"""
FloodIQ Frontend Dashboard
Connects to FastAPI backend for real flood intelligence data
"""

import json
import os

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from streamlit_folium import st_folium
import folium
from typing import Dict, Any, List, Optional

# Configuration
API_BASE_URL = "http://127.0.0.1:8000"
MUMBAI_CENTER = [19.0760, 72.8777]
ZOOM_LEVEL = 11

# GeoJSON path — place mumbai_wards.geojson here
GEOJSON_PATH = "data/wards/mumbai_wards.geojson"

# Risk color mapping
RISK_COLORS = {
    "CRITICAL": "#FF0000",
    "AT_RISK":  "#FFA500",
    "MODERATE": "#FFFF00",
    "READY":    "#00FF00",
}

# Page config
st.set_page_config(
    page_title="FloodIQ - Mumbai Flood Intelligence",
    page_icon="🌊",
    layout="wide"
)

def init_session_state() -> None:
    """Initialize session state variables"""
    if "selected_ward" not in st.session_state:
        st.session_state["selected_ward"] = None
    if "wards_data" not in st.session_state:
        st.session_state["wards_data"] = None

@st.cache_data(ttl=60)
def fetch_wards() -> Optional[List[Dict[str, Any]]]:
    """Fetch all wards from API"""
    try:
        response = requests.get(f"{API_BASE_URL}/wards", timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get("wards", [])
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to fetch wards: {str(e)}")
        return None

@st.cache_data(ttl=60)
def fetch_ward_detail(ward_id: str) -> Optional[Dict[str, Any]]:
    """Fetch detailed ward information"""
    try:
        response = requests.get(f"{API_BASE_URL}/wards/{ward_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to fetch ward details: {str(e)}")
        return None

def post_counterfactual(ward_id: str, drain_id: str, action: str) -> Optional[Dict[str, Any]]:
    """Post counterfactual analysis request"""
    try:
        payload = {"ward_id": ward_id, "drain_id": drain_id, "action": action}
        response = requests.post(f"{API_BASE_URL}/counterfactual", json=payload, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Counterfactual analysis failed: {str(e)}")
        return None

def post_budget_optimizer(ward_id: str, budget_inr: int) -> Optional[Dict[str, Any]]:
    """Post budget optimization request"""
    try:
        payload = {"ward_id": ward_id, "budget_inr": budget_inr}
        response = requests.post(f"{API_BASE_URL}/budget-optimizer", json=payload, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Budget optimization failed: {str(e)}")
        return None

def fetch_report(ward_id: str) -> Optional[bytes]:
    """Fetch PDF report for ward"""
    try:
        response = requests.get(f"{API_BASE_URL}/report/{ward_id}", timeout=30)
        response.raise_for_status()
        return response.content
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to generate report: {str(e)}")
        return None

def create_radar_chart(sub_scores: Dict[str, float]) -> go.Figure:
    """Create radar chart for ward sub-scores"""
    categories = list(sub_scores.keys())
    values = list(sub_scores.values())
    categories.append(categories[0])
    values.append(values[0])

    fig = go.Figure(data=go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        marker=dict(color='rgba(31, 119, 180, 0.8)'),
        line=dict(color='rgba(31, 119, 180, 1)', width=2)
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=400,
        margin=dict(l=80, r=80, t=20, b=20)
    )
    return fig

def create_choropleth_map(wards: List[Dict[str, Any]]) -> folium.Map:
    """
    Create Folium choropleth map using real Mumbai ward GeoJSON boundaries.
    Falls back to deterministic CircleMarkers if GeoJSON is missing.

    GeoJSON facts (mumbai_wards.geojson):
      - 24 features, exactly matching W01-W24
      - Ward identifier property: 'name'  (values: 'A', 'B', 'C' ... 'X')
      - We map feature index 0→W01, 1→W02, ... 23→W24
    """
    m = folium.Map(location=MUMBAI_CENTER, zoom_start=ZOOM_LEVEL, tiles="CartoDB positron")

    if os.path.exists(GEOJSON_PATH):
        # ── Real choropleth ──────────────────────────────────────────────────
        with open(GEOJSON_PATH, "r") as f:
            geojson_data = json.load(f)

        # Build lookup dicts keyed on sequential feature index (0-based)
        score_by_idx = {}
        label_by_idx = {}
        ward_id_by_idx = {}
        for i, ward in enumerate(wards[:24]):
            score_by_idx[i]   = ward.get("readiness_score", 0)
            label_by_idx[i]   = ward.get("risk_label", "UNKNOWN")
            ward_id_by_idx[i] = ward.get("ward_id", f"W{i+1:02d}")

        # Inject FloodIQ data into each GeoJSON feature's properties
        for idx, feature in enumerate(geojson_data["features"]):
            feature["properties"]["_fi_seq"]     = idx
            feature["properties"]["_fi_ward_id"] = ward_id_by_idx.get(idx, "N/A")
            feature["properties"]["_fi_score"]   = score_by_idx.get(idx, 0)
            feature["properties"]["_fi_label"]   = label_by_idx.get(idx, "N/A")

        # DataFrame for Choropleth join on _fi_seq
        seq_df = pd.DataFrame([
            {"_fi_seq": idx, "readiness_score": score}
            for idx, score in score_by_idx.items()
        ])

        # Choropleth layer (RdYlGn: red=low readiness, green=high readiness)
        folium.Choropleth(
            geo_data=geojson_data,
            name="Readiness Score",
            data=seq_df,
            columns=["_fi_seq", "readiness_score"],
            key_on="feature.properties._fi_seq",
            fill_color="RdYlGn",
            fill_opacity=0.75,
            line_opacity=0.5,
            line_color="#333333",
            legend_name="Ward Readiness Score (0–100)",
            nan_fill_color="#CCCCCC",
            nan_fill_opacity=0.4,
            highlight=True,
        ).add_to(m)

        # Transparent overlay for tooltips
        folium.GeoJson(
            geojson_data,
            name="Ward Info",
            style_function=lambda _: {
                "fillOpacity": 0,
                "color": "transparent",
                "weight": 0,
            },
            highlight_function=lambda _: {
                "weight": 2,
                "color": "#222222",
                "fillOpacity": 0.15,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["_fi_ward_id", "_fi_score", "_fi_label"],
                aliases=["Ward ID:", "Readiness Score:", "Risk Level:"],
                localize=True,
                sticky=True,
            ),
        ).add_to(m)

        folium.LayerControl().add_to(m)

    else:
        # ── Fallback: deterministic CircleMarkers (no random — no rerender flicker) ──
        import numpy as np
        rng  = np.random.default_rng(42)
        lats = rng.uniform(18.87, 19.27, 24)
        lons = rng.uniform(72.77, 73.00, 24)

        for i, ward in enumerate(wards):
            risk_label = ward.get("risk_label", "MODERATE")
            color      = RISK_COLORS.get(risk_label, "#FFFF00")
            score      = ward.get("readiness_score", 0)
            wid        = ward.get("ward_id", f"W{i+1:02d}")

            popup_html = f"""
            <div style="font-family: Arial; min-width: 200px;">
                <h4 style="margin: 0 0 10px 0;">{wid}</h4>
                <p><strong>Readiness Score:</strong> {score:.1f}/100</p>
                <p><strong>Risk Level:</strong> <span style="color:{color};">{risk_label}</span></p>
            </div>
            """
            folium.CircleMarker(
                location=[lats[i], lons[i]],
                radius=15,
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"{wid} — {risk_label}",
                color=color,
                fill=True,
                fill_opacity=0.6,
                weight=2,
            ).add_to(m)

    return m

def render_sidebar() -> None:
    """Render sidebar with city selector and metrics"""
    st.sidebar.title("🌊 FloodIQ")
    st.sidebar.markdown("---")

    st.sidebar.selectbox("Select City", ["Mumbai", "Chennai", "Bengaluru"], index=0)

    if st.session_state["wards_data"] is None:
        st.session_state["wards_data"] = fetch_wards()

    if st.session_state["wards_data"]:
        wards = st.session_state["wards_data"]
        total_wards    = len(wards)
        critical_wards = sum(1 for w in wards if w["risk_label"] == "CRITICAL")
        at_risk_wards  = sum(1 for w in wards if w["risk_label"] == "AT_RISK")

        st.sidebar.markdown("### 📊 City Overview")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Total Wards", total_wards)
        col2.metric("Critical", critical_wards, delta_color="inverse")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("At Risk", at_risk_wards)

        st.sidebar.markdown("### 🎯 Risk Legend")
        st.sidebar.markdown(
            f"<span style='color:{RISK_COLORS['CRITICAL']}'>●</span> CRITICAL (0-30)<br>"
            f"<span style='color:{RISK_COLORS['AT_RISK']}'>●</span> AT_RISK (31-60)<br>"
            f"<span style='color:{RISK_COLORS['MODERATE']}'>●</span> MODERATE (61-85)<br>"
            f"<span style='color:{RISK_COLORS['READY']}'>●</span> READY (86-100)",
            unsafe_allow_html=True
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **FloodIQ v0.2.0**  
    Causal Flood Intelligence Platform  
    *Team CivicSense*
    """)

def tab1_map() -> None:
    """Tab 1: Interactive Map"""
    st.header("🗺️ Mumbai Flood Risk Map")

    wards = fetch_wards()
    if not wards:
        st.warning("Unable to load ward data")
        return

    if os.path.exists(GEOJSON_PATH):
        st.success("✅ Showing real Mumbai ward boundaries")
    else:
        st.warning(f"GeoJSON not found at `{GEOJSON_PATH}` — showing approximate markers. "
                   "Place `mumbai_wards.geojson` there for real boundaries.")

    m = create_choropleth_map(wards)
    st.markdown("Hover over a ward to see its readiness score and risk level.")
    st_folium(m, width=1200, height=600, returned_objects=[])

def tab2_ward_detail() -> None:
    """Tab 2: Ward Detail View"""
    st.header("🏢 Ward Detail Analysis")

    wards = fetch_wards()
    if not wards:
        return

    ward_options  = {w["ward_id"]: f"{w['ward_id']} - {w['risk_label']}" for w in wards}
    selected_ward = st.selectbox(
        "Select Ward",
        options=list(ward_options.keys()),
        format_func=lambda x: ward_options[x],
        key="ward_selector"
    )
    st.session_state["selected_ward"] = selected_ward

    if selected_ward:
        ward_detail = fetch_ward_detail(selected_ward)
        if ward_detail:
            col1, col2, col3 = st.columns(3)
            score = ward_detail["readiness_score"]
            color = "red" if score <= 30 else "orange" if score <= 60 else "yellow" if score <= 85 else "green"

            col1.markdown(
                f"<h3 style='color:{color};'>Readiness Score</h3><h1>{score:.1f}/100</h1>",
                unsafe_allow_html=True
            )
            col2.metric("Risk Label", ward_detail["risk_label"])
            col3.metric("Population", f"{ward_detail.get('population') or 'N/A'}")

            st.subheader("Component Scores")
            fig = create_radar_chart(ward_detail["sub_scores"])
            st.plotly_chart(fig, use_container_width=True)

def tab3_what_if() -> None:
    """Tab 3: What-If Counterfactual Analysis"""
    st.header("🔮 What-If Analysis")

    if not st.session_state["selected_ward"]:
        st.warning("Please select a ward from the Map or Ward Detail tab first")
        return

    ward_id = st.session_state["selected_ward"]
    st.info(f"Analyzing Ward: {ward_id}")

    drain_options  = [f"drain_{i:02d}" for i in range(1, 11)]
    selected_drain = st.selectbox("Select Drain", options=drain_options)
    action         = st.selectbox("Select Action", options=["clear", "repair", "upgrade"])

    if st.button("🔍 Analyze Impact", type="primary"):
        with st.spinner("Running causal analysis..."):
            result = post_counterfactual(ward_id, selected_drain, action)
            if result:
                st.success(result["message"])
                col1, col2, col3 = st.columns(3)
                col1.metric("Risk Before", f"{result['risk_before']*100:.1f}%")
                col2.metric("Risk After",  f"{result['risk_after']*100:.1f}%")
                col3.metric("Risk Reduction", f"{result['risk_reduction_pct']:.1f}%",
                            delta=f"{result['risk_reduction_pct']:.1f}%")

                fig = go.Figure(data=[
                    go.Bar(name='Before', x=['Flood Risk'], y=[result['risk_before']*100]),
                    go.Bar(name='After',  x=['Flood Risk'], y=[result['risk_after']*100]),
                ])
                fig.update_layout(
                    title="Risk Reduction Analysis",
                    yaxis_title="Risk Percentage (%)",
                    barmode='group',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)

def tab4_budget() -> None:
    """Tab 4: Budget Optimizer"""
    st.header("💰 Budget Optimizer")

    if not st.session_state["selected_ward"]:
        st.warning("Please select a ward from the Map or Ward Detail tab first")
        return

    ward_id    = st.session_state["selected_ward"]
    st.info(f"Optimizing for Ward: {ward_id}")

    budget_inr = st.number_input(
        "Budget (INR)",
        min_value=100000,
        max_value=10000000,
        value=5000000,
        step=100000,
        format="%d"
    )

    if st.button("📊 Optimize Budget", type="primary"):
        with st.spinner("Running optimization..."):
            result = post_budget_optimizer(ward_id, budget_inr)
            if result:
                col1, col2 = st.columns(2)
                col1.metric("Total Cost",          f"₹{result['total_cost_inr']:,}")
                col2.metric("Budget Utilization",  f"{result['budget_utilization_pct']:.1f}%")
                st.metric("Damage Prevented",      f"₹{result['total_damage_prevented_crore']} Crore")

                st.subheader("Recommended Interventions")
                df = pd.DataFrame(result["selected_interventions"])
                df["cost_inr"]               = df["cost_inr"].apply(lambda x: f"₹{x:,}")
                df["damage_prevented_crore"] = df["damage_prevented_crore"].apply(lambda x: f"₹{x} Cr")
                if "roi_ratio" in df.columns:
                    df["roi_ratio"] = df["roi_ratio"].apply(lambda x: f"{x:.1f}x")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "drain_id":               "Drain ID",
                        "action":                 "Action",
                        "cost_inr":               "Cost (INR)",
                        "damage_prevented_crore": "Damage Prevented",
                        "roi_ratio":              "ROI",
                    }
                )

                st.subheader("📄 Generate Report")
                pdf_bytes = fetch_report(ward_id)
                if pdf_bytes:
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"FloodIQ_Report_{ward_id}.pdf",
                        mime="application/pdf"
                    )

def main() -> None:
    """Main application entry point"""
    init_session_state()
    render_sidebar()

    try:
        health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if health_response.status_code == 200:
            st.sidebar.success("✅ Connected to API")
        else:
            st.sidebar.error("❌ API connection issue")
    except:
        st.sidebar.error("❌ Cannot connect to API")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Map View",
        "🏢 Ward Detail",
        "🔮 What-If",
        "💰 Budget Optimizer"
    ])

    with tab1:
        tab1_map()
    with tab2:
        tab2_ward_detail()
    with tab3:
        tab3_what_if()
    with tab4:
        tab4_budget()

if __name__ == "__main__":
    main()