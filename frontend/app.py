"""
FloodIQ Frontend Dashboard
Connects to FastAPI backend for real flood intelligence data
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from streamlit_folium import st_folium
import folium
from typing import Dict, Any, List, Optional
import json

# Configuration
API_BASE_URL = "http://127.0.0.1:8000"
MUMBAI_CENTER = [19.0760, 72.8777]
ZOOM_LEVEL = 11

# Risk color mapping
RISK_COLORS = {
    "CRITICAL": "#FF0000",  # Red
    "AT_RISK": "#FFA500",    # Orange
    "MODERATE": "#FFFF00",   # Yellow
    "READY": "#00FF00"       # Green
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
        payload = {
            "ward_id": ward_id,
            "drain_id": drain_id,
            "action": action
        }
        response = requests.post(
            f"{API_BASE_URL}/counterfactual", 
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Counterfactual analysis failed: {str(e)}")
        return None

def post_budget_optimizer(ward_id: str, budget_inr: int) -> Optional[Dict[str, Any]]:
    """Post budget optimization request"""
    try:
        payload = {
            "ward_id": ward_id,
            "budget_inr": budget_inr
        }
        response = requests.post(
            f"{API_BASE_URL}/budget-optimizer",
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Budget optimization failed: {str(e)}")
        return None

def fetch_report(ward_id: str) -> Optional[bytes]:
    """Fetch PDF report for ward"""
    try:
        response = requests.get(
            f"{API_BASE_URL}/report/{ward_id}",
            timeout=30
        )
        response.raise_for_status()
        return response.content
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to generate report: {str(e)}")
        return None

def create_radar_chart(sub_scores: Dict[str, float]) -> go.Figure:
    """Create radar chart for ward sub-scores"""
    categories = list(sub_scores.keys())
    values = list(sub_scores.values())
    
    # Close the loop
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
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=False,
        height=400,
        margin=dict(l=80, r=80, t=20, b=20)
    )
    
    return fig

def create_choropleth_map(wards: List[Dict[str, Any]]) -> folium.Map:
    """Create Folium choropleth map of Mumbai wards"""
    # Create base map
    m = folium.Map(location=MUMBAI_CENTER, zoom_start=ZOOM_LEVEL)
    
    # Add ward circles (since we don't have actual geometries)
    for ward in wards:
        # Generate random nearby coordinates (in production, use actual ward centroids)
        import random
        lat = MUMBAI_CENTER[0] + random.uniform(-0.05, 0.05)
        lon = MUMBAI_CENTER[1] + random.uniform(-0.05, 0.05)
        
        # Determine color based on risk label
        risk_label = ward.get("risk_label", "MODERATE")
        color = RISK_COLORS.get(risk_label, "#FFFF00")
        
        # Create popup HTML
        popup_html = f"""
        <div style="font-family: Arial; min-width: 200px;">
            <h4 style="margin: 0 0 10px 0;">{ward['ward_id']}</h4>
            <p><strong>Readiness Score:</strong> {ward['readiness_score']:.1f}/100</p>
            <p><strong>Risk Level:</strong> <span style="color: {color};">{risk_label}</span></p>
            <p><strong>Population:</strong> {ward['population']:,}</p>
            <p><em>Click for detailed view</em></p>
        </div>
        """
        
        # Add circle marker
        folium.CircleMarker(
            location=[lat, lon],
            radius=15,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{ward['ward_id']} - {risk_label}",
            color=color,
            fill=True,
            fillOpacity=0.6,
            weight=2
        ).add_to(m)
        
        # Add ward label
        folium.map.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                icon_size=(30, 15),
                icon_anchor=(15, 7),
                html=f'<div style="font-size: 8pt; font-weight: bold;">{ward["ward_id"]}</div>'
            )
        ).add_to(m)
    
    return m

def render_sidebar() -> None:
    """Render sidebar with city selector and metrics"""
    st.sidebar.title("🌊 FloodIQ")
    st.sidebar.markdown("---")
    
    # City selector
    city = st.sidebar.selectbox(
        "Select City",
        ["Mumbai", "Chennai", "Bengaluru"],
        index=0
    )
    
    # Fetch ward data if not in session
    if st.session_state["wards_data"] is None:
        st.session_state["wards_data"] = fetch_wards()
    
    if st.session_state["wards_data"]:
        wards = st.session_state["wards_data"]
        
        # Calculate metrics
        total_wards = len(wards)
        critical_wards = sum(1 for w in wards if w["risk_label"] == "CRITICAL")
        at_risk_wards = sum(1 for w in wards if w["risk_label"] == "AT_RISK")
        
        # Display metrics
        st.sidebar.markdown("### 📊 City Overview")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Total Wards", total_wards)
        col2.metric("Critical", critical_wards, delta_color="inverse")
        
        col1, col2 = st.sidebar.columns(2)
        col1.metric("At Risk", at_risk_wards)
        
        # Risk legend
        st.sidebar.markdown("### 🎯 Risk Legend")
        st.sidebar.markdown(
            f"<span style='color: {RISK_COLORS['CRITICAL']}'>●</span> CRITICAL (0-30)<br>"
            f"<span style='color: {RISK_COLORS['AT_RISK']}'>●</span> AT_RISK (31-60)<br>"
            f"<span style='color: {RISK_COLORS['MODERATE']}'>●</span> MODERATE (61-85)<br>"
            f"<span style='color: {RISK_COLORS['READY']}'>●</span> READY (86-100)",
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
    
    # Fetch ward data
    wards = fetch_wards()
    if not wards:
        st.warning("Unable to load ward data")
        return
    
    # Create map
    m = create_choropleth_map(wards)
    
    # Display map with click handling - added returned_objects=[] to prevent re-render loop
    st.markdown("Click on any ward to select it for detailed analysis")
    map_data = st_folium(m, width=1200, height=600, returned_objects=[])
    
    # Handle ward selection from map click
    if map_data and map_data.get("last_object_clicked"):
        # In production, you'd match coordinates to ward IDs
        # For demo, we'll just show the clicked coordinates
        st.info(f"Selected coordinates: {map_data['last_object_clicked']}")

def tab2_ward_detail() -> None:
    """Tab 2: Ward Detail View"""
    st.header("🏢 Ward Detail Analysis")
    
    # Ward selector
    wards = fetch_wards()
    if not wards:
        return
    
    ward_options = {w["ward_id"]: f"{w['ward_id']} - {w['risk_label']}" for w in wards}
    selected_ward = st.selectbox(
        "Select Ward",
        options=list(ward_options.keys()),
        format_func=lambda x: ward_options[x],
        key="ward_selector"
    )
    
    # Update session state
    st.session_state["selected_ward"] = selected_ward
    
    # Fetch ward details
    if selected_ward:
        ward_detail = fetch_ward_detail(selected_ward)
        
        if ward_detail:
            # Display metrics
            col1, col2, col3 = st.columns(3)
            
            # Determine color for readiness score
            score = ward_detail["readiness_score"]
            if score <= 30:
                color = "red"
            elif score <= 60:
                color = "orange"
            elif score <= 85:
                color = "yellow"
            else:
                color = "green"
            
            col1.markdown(
                f"<h3 style='color: {color};'>Readiness Score</h3>"
                f"<h1>{score:.1f}/100</h1>",
                unsafe_allow_html=True
            )
            
            col2.metric(
                "Risk Label", 
                ward_detail["risk_label"]
            )
            
            col3.metric(
                "Population", 
                f"{ward_detail.get('population') or 'N/A'}"
            )
            
            # Radar chart for sub-scores
            st.subheader("Component Scores")
            fig = create_radar_chart(ward_detail["sub_scores"])
            st.plotly_chart(fig, use_container_width=True)

def tab3_what_if() -> None:
    """Tab 3: What-If Counterfactual Analysis"""
    st.header("🔮 What-If Analysis")
    
    # Check if ward is selected
    if not st.session_state["selected_ward"]:
        st.warning("Please select a ward from the Map or Ward Detail tab first")
        return
    
    ward_id = st.session_state["selected_ward"]
    st.info(f"Analyzing Ward: {ward_id}")
    
    # Drain selector (using synthetic options)
    drain_options = [f"drain_{i:02d}" for i in range(1, 11)]
    selected_drain = st.selectbox(
        "Select Drain",
        options=drain_options
    )
    
    # Action selector
    action = st.selectbox(
        "Select Action",
        options=["clear", "repair", "upgrade"]
    )
    
    # Analyze button
    if st.button("🔍 Analyze Impact", type="primary"):
        with st.spinner("Running causal analysis..."):
            result = post_counterfactual(ward_id, selected_drain, action)
            
            if result:
                # Display success message
                st.success(result["message"])
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                col1.metric("Risk Before", f"{result['risk_before']*100:.1f}%")
                col2.metric("Risk After", f"{result['risk_after']*100:.1f}%")
                col3.metric(
                    "Risk Reduction", 
                    f"{result['risk_reduction_pct']:.1f}%",
                    delta=f"{result['risk_reduction_pct']:.1f}%"
                )
                
                # Bar chart comparison
                fig = go.Figure(data=[
                    go.Bar(name='Before', x=['Flood Risk'], y=[result['risk_before']*100]),
                    go.Bar(name='After', x=['Flood Risk'], y=[result['risk_after']*100])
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
    
    # Check if ward is selected
    if not st.session_state["selected_ward"]:
        st.warning("Please select a ward from the Map or Ward Detail tab first")
        return
    
    ward_id = st.session_state["selected_ward"]
    st.info(f"Optimizing for Ward: {ward_id}")
    
    # Budget input
    budget_inr = st.number_input(
        "Budget (INR)",
        min_value=100000,
        max_value=10000000,
        value=5000000,
        step=100000,
        format="%d"
    )
    
    # Optimize button
    if st.button("📊 Optimize Budget", type="primary"):
        with st.spinner("Running optimization..."):
            result = post_budget_optimizer(ward_id, budget_inr)
            
            if result:
                # Display metrics
                col1, col2 = st.columns(2)
                col1.metric(
                    "Total Cost", 
                    f"₹{result['total_cost_inr']:,}"
                )
                col2.metric(
                    "Budget Utilization", 
                    f"{result['budget_utilization_pct']:.1f}%"
                )
                
                st.metric(
                    "Damage Prevented", 
                    f"₹{result['total_damage_prevented_crore']} Crore"
                )
                
                # Display interventions table
                st.subheader("Recommended Interventions")
                
                # Convert to DataFrame for better display
                df = pd.DataFrame(result["selected_interventions"])
                
                # Format columns
                df["cost_inr"] = df["cost_inr"].apply(lambda x: f"₹{x:,}")
                df["damage_prevented_crore"] = df["damage_prevented_crore"].apply(lambda x: f"₹{x} Cr")
                if "roi_ratio" in df.columns:
                    df["roi_ratio"] = df["roi_ratio"].apply(lambda x: f"{x:.1f}x")
                
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "drain_id": "Drain ID",
                        "action": "Action",
                        "cost_inr": "Cost (INR)",
                        "damage_prevented_crore": "Damage Prevented",
                        "roi": "ROI"
                    }
                )
                
                # PDF Report download
                st.subheader("📄 Generate Report")
                pdf_bytes = fetch_report(ward_id)
                if pdf_bytes:
                    st.download_button(
                        label="📥 Download PDF Report",
                        data = pdf_bytes,
                        file_name= f"FloodIQ_Report_{ward_id}.pdf",
                        mime="application/pdf"
                    )
                
                   

def main() -> None:
    """Main application entry point"""
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Check API health
    try:
        health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if health_response.status_code == 200:
            st.sidebar.success("✅ Connected to API")
        else:
            st.sidebar.error("❌ API connection issue")
    except:
        st.sidebar.error("❌ Cannot connect to API")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Map View", 
        "🏢 Ward Detail", 
        "🔮 What-If", 
        "💰 Budget Optimizer"
    ])
    
    # Render each tab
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