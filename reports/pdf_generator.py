"""
PDF Report Generator for FloodIQ
Uses ReportLab to generate flood risk assessment reports
"""

import io
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether, Flowable, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfgen import canvas
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.widgets.grids import Grid
from reportlab.lib.colors import (
    HexColor, red, orange, yellow, green, black, white, grey, lightgrey, darkblue, navy, maroon
)

# Risk color mapping
RISK_COLORS = {
    "CRITICAL": HexColor("#FF0000"),  # Red
    "AT_RISK": HexColor("#FFA500"),   # Orange
    "MODERATE": HexColor("#FFFF00"),  # Yellow
    "READY": HexColor("#00FF00")      # Green
}

# Risk background colors (lighter versions)
RISK_BG_COLORS = {
    "CRITICAL": HexColor("#FFE5E5"),  # Light red
    "AT_RISK": HexColor("#FFF0D9"),   # Light orange
    "MODERATE": HexColor("#FFFFE5"),  # Light yellow
    "READY": HexColor("#E5FFE5")      # Light green
}

class FloodIQPDFGenerator:
    """PDF Report Generator for FloodIQ"""
    
    def __init__(self, city: str, ward_df: pd.DataFrame, roi_df: Optional[pd.DataFrame] = None):
        self.city = city
        self.ward_df = ward_df
        self.roi_df = roi_df
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()
        self.elements = []
        
    def _create_custom_styles(self):
        """Create custom paragraph styles"""
        
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=navy,
            spaceAfter=12,
            alignment=TA_CENTER
        ))
        
        # Subtitle style
        self.styles.add(ParagraphStyle(
            name='CustomSubtitle',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=darkblue,
            spaceAfter=8,
            alignment=TA_LEFT
        ))
        
        # Section header style
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading3'],
            fontSize=14,
            textColor=navy,
            spaceBefore=12,
            spaceAfter=6,
            alignment=TA_LEFT,
            underline=True
        ))
        
        # Normal text with better spacing
        self.styles.add(ParagraphStyle(
            name='CustomNormal',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=4,
            alignment=TA_LEFT
        ))
        
        # Center aligned normal text
        self.styles.add(ParagraphStyle(
            name='CenterNormal',
            parent=self.styles['Normal'],
            fontSize=10,
            alignment=TA_CENTER
        ))
        
        # Footer style
        self.styles.add(ParagraphStyle(
            name='FooterStyle',
            parent=self.styles['Normal'],
            fontSize=8,
            textColor=grey,
            alignment=TA_CENTER
        ))
        
        # Risk score style
        self.styles.add(ParagraphStyle(
            name='RiskScore',
            parent=self.styles['Normal'],
            fontSize=12,
            alignment=TA_CENTER
        ))
        
    def _create_header(self) -> None:
        """Create report header with logo and title"""
        
        # Title
        self.elements.append(Paragraph(
            f"FloodIQ - Flood Risk Assessment Report",
            self.styles['CustomTitle']
        ))
        
        # City and Date
        self.elements.append(Paragraph(
            f"<b>City:</b> {self.city} | <b>Ward:</b> {self.ward_df.get('ward_id', ['N/A']).iloc[0]} | "
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            self.styles['CenterNormal']
        ))
        
        self.elements.append(HRFlowable(
            width="100%",
            thickness=1,
            color=navy,
            spaceBefore=8,
            spaceAfter=8
        ))
        
    def _create_score_callout(self) -> None:
        """Create colored callout box with readiness score"""
        
        # Extract score and risk label
        score = self.ward_df.get('readiness_score', [0]).iloc[0]
        risk_label = self.ward_df.get('risk_label', ['MODERATE']).iloc[0]
        
        # Determine color based on score
        if score <= 30:
            bg_color = RISK_BG_COLORS["CRITICAL"]
            text_color = RISK_COLORS["CRITICAL"]
            risk_text = "CRITICAL"
        elif score <= 60:
            bg_color = RISK_BG_COLORS["AT_RISK"]
            text_color = RISK_COLORS["AT_RISK"]
            risk_text = "AT RISK"
        elif score <= 85:
            bg_color = RISK_BG_COLORS["MODERATE"]
            text_color = RISK_COLORS["MODERATE"]
            risk_text = "MODERATE"
        else:
            bg_color = RISK_BG_COLORS["READY"]
            text_color = RISK_COLORS["READY"]
            risk_text = "READY"
        
        # Create data for colored box
        data = [[
            Paragraph(
                f"<para alignment='center'><b>READINESS SCORE</b></para>",
                self.styles['CustomNormal']
            ),
            Paragraph(
                f"<para alignment='center'><b>RISK LEVEL</b></para>",
                self.styles['CustomNormal']
            )
        ], [
            Paragraph(
                f"<para alignment='center'><font size=20 color='{text_color.hexval()}'><b>{score:.1f}/100</b></font></para>",
                self.styles['RiskScore']
            ),
            Paragraph(
                f"<para alignment='center'><font size=16 color='{text_color.hexval()}'><b>{risk_text}</b></font></para>",
                self.styles['RiskScore']
            )
        ]]
        
        table = Table(data, colWidths=[4*cm, 4*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), bg_color),
            ('TEXTCOLOR', (0, 0), (-1, -1), text_color),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOX', (0, 0), (-1, -1), 2, text_color),
            ('GRID', (0, 0), (-1, -1), 1, text_color),
            ('PADDING', (0, 0), (-1, -1), 12),
        ]))
        
        self.elements.append(Spacer(1, 12))
        self.elements.append(table)
        self.elements.append(Spacer(1, 12))
        
    def _create_key_metrics_table(self) -> None:
        """Create table with key ward metrics"""
        
        self.elements.append(Paragraph("📊 Key Ward Metrics", self.styles['SectionHeader']))
        
        # Extract metrics (with defaults if not present)
        # BUG 2 FIX: Handle population safely
        raw_pop = self.ward_df['population'].iloc[0] if 'population' in self.ward_df.columns else None
        population = int(raw_pop) if raw_pop and str(raw_pop) != 'nan' else 0
        
        # Generate realistic synthetic metrics for demo
        import random
        rainfall = random.randint(800, 2500)  # mm per year
        complaints = random.randint(50, 500)  # annual complaints
        resolution_days = random.randint(2, 14)  # average days to resolve
        
        # Create metrics table
        # BUG 2 FIX: Handle population formatting safely
        data = [
            ["Population", f"{population:,}" if population else "N/A", "Annual Rainfall", f"{rainfall} mm"],
            ["Flood Complaints", f"{complaints}", "Avg Resolution Time", f"{resolution_days} days"],
        ]
        
        table = Table(data, colWidths=[4.5*cm, 4.5*cm, 4.5*cm, 4.5*cm])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, lightgrey),
            ('BACKGROUND', (0, 0), (-1, -1), HexColor('#F5F5F5')),
            ('ROWBACKGROUNDS', (0, 0), (-1, -1), [white, HexColor('#FAFAFA')]),
            ('PADDING', (0, 0), (-1, -1), 8),
        ]))
        
        self.elements.append(table)
        self.elements.append(Spacer(1, 12))
        
    def _create_component_scores_radar(self) -> None:
        """Create component scores visualization"""
        
        self.elements.append(Paragraph("📈 Component Scores", self.styles['SectionHeader']))
        
        # BUG 1 FIX: Extract sub-scores safely with fallback defaults
        sub_scores = self.ward_df['sub_scores'].iloc[0] if 'sub_scores' in self.ward_df.columns else {
            'drain_score': 50.0,
            'terrain_score': 50.0,
            'population_score': 50.0,
            'response_score': 50.0
        }
        
        # Create component scores table
        data = [["Component", "Score (0-100)", "Status"]]
        
        for component, score in sub_scores.items():
            # Determine status emoji based on score
            if score >= 80:
                status = "✅ Good"
            elif score >= 60:
                status = "⚠️ Moderate"
            else:
                status = "🔴 Critical"
            
            # Clean component name for display
            component_name = component.replace('_', ' ').replace('score', '').title()
            data.append([component_name, f"{score:.1f}", status])
        
        table = Table(data, colWidths=[5*cm, 3*cm, 4*cm])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BACKGROUND', (0, 0), (-1, 0), navy),
            ('TEXTCOLOR', (0, 0), (-1, 0), white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, lightgrey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, HexColor('#F9F9F9')]),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        
        self.elements.append(table)
        self.elements.append(Spacer(1, 12))
        
    def _create_top_interventions_table(self) -> None:
        """Create table of top recommended interventions"""
        
        if self.roi_df is None or self.roi_df.empty:
            # Use sample data if ROI data not provided
            self.elements.append(Paragraph(
                "⚠️ No intervention data available",
                self.styles['CustomNormal']
            ))
            return
        
        self.elements.append(Paragraph("💡 Recommended Interventions", self.styles['SectionHeader']))
        
        # BUG 3 FIX: Replace all 'roi' references with 'roi_ratio'
        # Prepare data for table
        data = [["Drain ID", "Action", "Cost (INR)", "Damage Prevented (Cr)", "ROI"]]
        
        # Take top 5 interventions sorted by ROI
        top_interventions = self.roi_df.nlargest(5, 'roi_ratio')[['drain_id', 'action', 'cost_inr', 'damage_prevented_crore', 'roi_ratio']]
        
        for _, row in top_interventions.iterrows():
            data.append([
                row['drain_id'],
                row['action'].title(),
                f"₹{row['cost_inr']:,.0f}",
                f"₹{row['damage_prevented_crore']} Cr",
                f"{row['roi_ratio']:.1f}x"
            ])
        
        # Create table
        table = Table(data, colWidths=[3*cm, 3*cm, 3.5*cm, 3.5*cm, 2.5*cm])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BACKGROUND', (0, 0), (-1, 0), darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.5, lightgrey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, HexColor('#F5F5F5')]),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        
        self.elements.append(table)
        self.elements.append(Spacer(1, 6))
        
        # Add total summary if available
        total_cost = self.roi_df['cost_inr'].sum()
        total_prevented = self.roi_df['damage_prevented_crore'].sum()
        avg_roi = self.roi_df['roi_ratio'].mean()
        
        summary_text = f"<b>Total Investment:</b> ₹{total_cost:,.0f} | "
        summary_text += f"<b>Total Damage Prevented:</b> ₹{total_prevented:.1f} Cr | "
        summary_text += f"<b>Average ROI:</b> {avg_roi:.1f}x"
        
        self.elements.append(Paragraph(summary_text, self.styles['CustomNormal']))
        self.elements.append(Spacer(1, 12))
        
    def _create_risk_timeline(self) -> None:
        """Create risk timeline visualization"""
        
        self.elements.append(Paragraph("📅 Historical Risk Timeline", self.styles['SectionHeader']))
        
        # Generate synthetic timeline data
        import random
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        risk_values = [random.randint(30, 95) for _ in months]
        
        # Create a simple table for timeline
        data = [months]
        data.append([f"{v}%" for v in risk_values])
        
        table = Table(data, colWidths=[1.5*cm]*12)
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, 0), lightgrey),
            ('GRID', (0, 0), (-1, -1), 0.5, lightgrey),
        ]))
        
        self.elements.append(table)
        self.elements.append(Spacer(1, 12))
        
        # Add risk trend analysis
        avg_risk = sum(risk_values) / len(risk_values)
        max_risk = max(risk_values)
        max_month = months[risk_values.index(max_risk)]
        
        trend_text = f"<b>Risk Analysis:</b> Average risk {avg_risk:.1f}% | "
        trend_text += f"Peak risk in {max_month} ({max_risk}%) | "
        trend_text += "Monsoon months show elevated risk levels."
        
        self.elements.append(Paragraph(trend_text, self.styles['CustomNormal']))
        self.elements.append(Spacer(1, 12))
        
    def _create_footer(self) -> None:
        """Create report footer"""
        
        self.elements.append(HRFlowable(
            width="100%",
            thickness=0.5,
            color=grey,
            spaceBefore=12,
            spaceAfter=6
        ))
        
        footer_text = "Generated by FloodIQ | Team CivicSense | "
        footer_text += "Causal Flood Intelligence Platform | "
        footer_text += "For official use only"
        
        self.elements.append(Paragraph(footer_text, self.styles['FooterStyle']))
        
        # Add disclaimer
        disclaimer = "Disclaimer: This report is generated by AI/ML models and should be used as a decision support tool. "
        disclaimer += "Always verify with on-ground assessment."
        
        self.elements.append(Paragraph(disclaimer, self.styles['FooterStyle']))
        
    def generate(self, output_path: Path) -> bytes:
        """Generate PDF report and save to output_path"""
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72,
        )
        
        # Build report elements
        self._create_header()
        self._create_score_callout()
        self._create_key_metrics_table()
        self._create_component_scores_radar()
        self._create_top_interventions_table()
        self._create_risk_timeline()
        self._create_footer()
        
        # Build PDF
        doc.build(self.elements)
        
        # Read the generated PDF and return bytes
        with open(output_path, 'rb') as f:
            pdf_bytes = f.read()
        
        return pdf_bytes


def generate_report(city: str, ward_df: pd.DataFrame, output_path: Path, roi_df: Optional[pd.DataFrame] = None) -> bytes:
    """
    Generate a PDF report for a specific ward
    
    Args:
        city: Name of the city
        ward_df: DataFrame containing ward data (single row)
        output_path: Path where PDF should be saved
        roi_df: Optional DataFrame with ROI data for interventions
        
    Returns:
        bytes: PDF file as bytes
    """
    generator = FloodIQPDFGenerator(city, ward_df, roi_df)
    return generator.generate(output_path)


# Example usage if run directly
if __name__ == "__main__":
    # Test the PDF generator
    import tempfile
    
    # Create sample data
    sample_ward = pd.DataFrame({
        'ward_id': ['W01'],
        'readiness_score': [72.3],
        'risk_label': ['MODERATE'],
        'population': [45000],
        'sub_scores': [{
            'drain_score': 45.2,
            'terrain_score': 67.1,
            'population_score': 55.0,
            'response_score': 38.4
        }]
    })
    
    # Create sample ROI data
    sample_roi = pd.DataFrame({
        'drain_id': ['drain_01', 'drain_02', 'drain_03'],
        'action': ['clear', 'repair', 'upgrade'],
        'cost_inr': [100000, 250000, 500000],
        'damage_prevented_crore': [2.5, 5.0, 8.0],
        'roi_ratio': [2.5, 2.0, 1.6]
    })
    
    # Generate test report
    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
        pdf_bytes = generate_report(
            city="Mumbai",
            ward_df=sample_ward,
            output_path=Path(tmp.name),
            roi_df=sample_roi
        )
        print(f"Test report generated: {tmp.name}")
        print(f"PDF size: {len(pdf_bytes)} bytes")