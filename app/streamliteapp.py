# app.py - Wine Quality Predictor (Streamlit Version - FIXED)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="🍷 Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD MODEL
# ============================================
import os

@st.cache_resource
def load_model():
    # Try multiple paths
    paths = [
        'rf_model.joblib',
        '../models/rf_model.joblib',
        'models/rf_model.joblib'
    ]
    for path in paths:
        if os.path.exists(path):
            return joblib.load(path)
    
    # If no model found
    st.error("⚠️ Model file not found. Please ensure 'rf_model.joblib' is in the app folder.")
    st.stop()

model = load_model()

# ============================================
# HEADER
# ============================================
st.markdown("""
<div style="text-align: center; padding: 20px 0; border-bottom: 3px solid #1565c0; margin-bottom: 20px;">
    <h1 style="color: #0d47a1; font-size: 40px; margin: 0;">🍷 Wine Quality Predictor</h1>
    <p style="color: #1a237e; font-size: 18px; margin: 5px 0 0 0;">Predict wine quality based on chemical properties</p>
</div>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR - INPUTS
# ============================================
with st.sidebar:
    st.header("📝 Enter Wine Properties")
    
    fixed_acidity = st.slider("Fixed Acidity", 4.0, 16.0, 8.0, 0.1, help="Tartaric acid content")
    volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.5, 0.5, 0.01, help="Acetic acid content")
    citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3, 0.01, help="Citric acid content")
    chlorides = st.slider("Chlorides", 0.01, 0.2, 0.08, 0.001, help="Salt content")
    total_sulfur_dioxide = st.slider("Total Sulfur Dioxide", 1, 300, 50, 1, help="Preservative content")
    density = st.slider("Density", 0.98, 1.01, 0.996, 0.001, help="Wine density")
    sulphates = st.slider("Sulphates", 0.3, 2.0, 0.6, 0.01, help="Sulfur compounds")
    alcohol = st.slider("Alcohol (%)", 8.0, 15.0, 10.5, 0.1, help="Alcohol percentage")
    
    predict_btn = st.button("🔮 Predict Quality", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.9em; color: #1a237e;">
        <p><strong>ℹ️ Features with weak correlation were removed:</strong></p>
        <p>Residual Sugar, Free Sulfur Dioxide, pH</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.caption("Built with ❤️ using Random Forest | SEED AIML 2026")

# ============================================
# MAIN CONTENT - ABOUT & FEATURES (FIXED VISIBILITY)
# ============================================
with st.expander("ℹ️ About This Tool", expanded=False):
    st.markdown("""
    <div style="padding: 20px; background-color: #e3f2fd; border-radius: 10px; border: 2px solid #1565c0;">
        <h3 style="color: #0d47a1; font-size: 20px;">🍷 Wine Quality Predictor</h3>
        <p style="font-size: 16px; color: #1a237e; line-height: 1.8;">
            This AI-powered tool predicts the quality of wine based on its chemical properties.
            Trained on the <strong style="color: #0d47a1;">UCI Wine Quality Dataset</strong>.
        </p>
        <div style="background: white; padding: 15px; border-radius: 8px; margin: 10px 0; border: 1px solid #bbdefb;">
            <h4 style="color: #0d47a1; font-size: 16px;">📊 Quality Scale</h4>
            <ul style="font-size: 15px; color: #1a237e; line-height: 2;">
                <li><strong style="color: #c62828;">🍷 Bad (3-5)</strong> - Low quality wine</li>
                <li><strong style="color: #f57c00;">🍷 Medium (6)</strong> - Average quality wine</li>
                <li><strong style="color: #2e7d32;">🍷 Good (7-9)</strong> - High quality wine</li>
            </ul>
        </div>
        <div style="background: #fff3e0; padding: 12px; border-radius: 8px; border-left: 4px solid #e65100;">
            <p style="font-size: 14px; color: #bf360c; margin: 0;">
                ⚠️ <strong>Disclaimer:</strong> This is a demonstration tool. Always consult with wine experts 
                for professional wine evaluation.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with st.expander("🔍 Understanding the Features", expanded=False):
    st.markdown("""
    <div style="padding: 20px; background-color: #f5f5f5; border-radius: 10px; border: 2px solid #1565c0;">
        <h3 style="color: #0d47a1; font-size: 20px;">🔍 Wine Features Explained</h3>
        <p style="font-size: 15px; color: #1a237e; margin-bottom: 15px;">
            These chemical properties help determine wine quality.
        </p>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px;">
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #1565c0;">
                <strong style="color: #0d47a1; font-size: 14px;">🍇 Fixed Acidity</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Tartaric acid content. Higher acidity = crisper wine.</p>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #c62828;">
                <strong style="color: #b71c1c; font-size: 14px;">🍇 Volatile Acidity</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Acetic acid content. Too high = vinegar taste (bad).</p>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #2e7d32;">
                <strong style="color: #1b5e20; font-size: 14px;">🍇 Citric Acid</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Adds freshness and flavor to wine.</p>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #6a1b9a;">
                <strong style="color: #4a148c; font-size: 14px;">🍇 Alcohol</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Percentage of alcohol. Higher = fuller body.</p>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #00695c;">
                <strong style="color: #004d40; font-size: 14px;">🍇 Sulphates</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Sulfur content. Helps preserve wine quality.</p>
            </div>
            <div style="background: white; padding: 12px; border-radius: 8px; border-left: 4px solid #e65100;">
                <strong style="color: #bf360c; font-size: 14px;">🍇 Density</strong>
                <p style="margin: 5px 0 0 0; font-size: 14px; color: #1a237e;">Wine density. Related to sugar and alcohol content.</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# PREDICTION (FIXED: Handles String Predictions)
# ============================================
if predict_btn:
    with st.spinner("🔮 Predicting wine quality..."):
        # Create input array
        features = np.array([[
            fixed_acidity, volatile_acidity, citric_acid,
            chlorides, total_sulfur_dioxide, density,
            sulphates, alcohol
        ]])
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = np.max(probabilities) * 100
        
        # ============================================
        # FIX: Handle Both String and Numeric Predictions
        # ============================================
        if isinstance(prediction, str):
            # String predictions (Bad, Medium, Good)
            if prediction.lower() == 'bad':
                category = "Bad"
                color = "#E74C3C"
                recommendation = "❌ Low quality wine. May not meet consumer expectations."
                score_display = "3-5"
            elif prediction.lower() == 'medium':
                category = "Medium"
                color = "#F39C12"
                recommendation = "⚖️ Average quality. Acceptable but not exceptional."
                score_display = "6"
            else:  # Good
                category = "Good"
                color = "#2ECC71"
                recommendation = "✅ High quality wine. Excellent choice for consumers!"
                score_display = "7-9"
        else:
            # Numeric predictions (3-9)
            pred = int(prediction)
            if pred <= 5:
                category = "Bad"
                color = "#E74C3C"
                recommendation = "❌ Low quality wine. May not meet consumer expectations."
                score_display = pred
            elif pred == 6:
                category = "Medium"
                color = "#F39C12"
                recommendation = "⚖️ Average quality. Acceptable but not exceptional."
                score_display = pred
            else:
                category = "Good"
                color = "#2ECC71"
                recommendation = "✅ High quality wine. Excellent choice for consumers!"
                score_display = pred
        
        # ============================================
        # DISPLAY RESULTS
        # ============================================
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(label="📊 Quality Score", value=f"{score_display}/10", delta=category)
        
        with col2:
            st.metric(label="📈 Confidence", value=f"{confidence:.1f}%", 
                     delta="High" if confidence > 70 else "Medium")
        
        with col3:
            st.metric(label="🏷️ Category", value=f"🍷 {category}",
                     delta=recommendation[:20] + "...")
        
        # ============================================
        # GAUGE CHART
        # ============================================
        st.markdown("---")
        st.subheader("📊 Confidence Gauge")
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Confidence %"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 50], 'color': "#ffebee"},
                    {'range': [50, 75], 'color': "#fff3e0"},
                    {'range': [75, 100], 'color': "#e8f5e9"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': confidence
                }
            }
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
        
        # ============================================
        # RECOMMENDATION
        # ============================================
        st.markdown("---")
        st.subheader("💡 Recommendation")
        
        if category == "Good":
            st.success(f"✅ {recommendation}")
            st.balloons()
        elif category == "Medium":
            st.warning(f"⚖️ {recommendation}")
        else:
            st.error(f"❌ {recommendation}")
        
        # ============================================
        # INPUT SUMMARY
        # ============================================
        with st.expander("🔍 See All Input Values"):
            input_data = {
                "Feature": ["Fixed Acidity", "Volatile Acidity", "Citric Acid", 
                           "Chlorides", "Total Sulfur Dioxide", "Density", 
                           "Sulphates", "Alcohol"],
                "Value": [fixed_acidity, volatile_acidity, citric_acid, 
                         chlorides, total_sulfur_dioxide, density, 
                         sulphates, alcohol]
            }
            df_input = pd.DataFrame(input_data)
            st.dataframe(df_input, use_container_width=True, hide_index=True)

# ============================================
# EXAMPLES SECTION
# ============================================
with st.expander("📋 Try Example Wines", expanded=False):
    st.markdown("**Click a button below to try an example wine:**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🍷 Good Wine (7-9)", use_container_width=True):
            st.session_state.fixed_acidity = 9.0
            st.session_state.volatile_acidity = 0.4
            st.session_state.citric_acid = 0.3
            st.session_state.chlorides = 0.09
            st.session_state.total_sulfur_dioxide = 60
            st.session_state.density = 0.996
            st.session_state.sulphates = 0.7
            st.session_state.alcohol = 11.5
            st.rerun()
    
    with col2:
        if st.button("🍷 Medium Wine (6)", use_container_width=True):
            st.session_state.fixed_acidity = 8.3
            st.session_state.volatile_acidity = 0.6
            st.session_state.citric_acid = 0.2
            st.session_state.chlorides = 0.08
            st.session_state.total_sulfur_dioxide = 50
            st.session_state.density = 0.9968
            st.session_state.sulphates = 0.62
            st.session_state.alcohol = 10.5
            st.rerun()
    
    with col3:
        if st.button("🍷 Bad Wine (3-5)", use_container_width=True):
            st.session_state.fixed_acidity = 7.4
            st.session_state.volatile_acidity = 0.7
            st.session_state.citric_acid = 0.0
            st.session_state.chlorides = 0.076
            st.session_state.total_sulfur_dioxide = 34
            st.session_state.density = 0.9978
            st.session_state.sulphates = 0.56
            st.session_state.alcohol = 9.4
            st.rerun()
    
    st.markdown("---")
    st.caption("Click any button above to auto-fill, then click 'Predict Quality' in the sidebar.")

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #1a237e; font-size: 0.9em; padding: 15px 0;">
    Built with ❤️ using Random Forest | SEED AIML Internship 2026
    <br>
    <span style="color: #0d47a1;">Wine Quality Prediction System</span>
</div>
""", unsafe_allow_html=True)