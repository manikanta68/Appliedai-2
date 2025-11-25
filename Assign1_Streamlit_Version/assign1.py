"""
Amazon Bin Classifier - Professional Multi-Page Website
Run with: streamlit run assign1.py
"""

import streamlit as st
from pathlib import Path
import os

# Page config
st.set_page_config(
    page_title="AI Bin Classifier Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional styling
st.markdown("""
<style>
    /* Main gradient background */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }

    /* Content container with glass effect */
    .block-container {
        background: rgba(255, 255, 255, 0.98);
        border-radius: 25px;
        padding: 3rem;
        margin-top: 2rem;
        box-shadow: 0 25px 70px rgba(0,0,0,0.3);
        backdrop-filter: blur(10px);
    }

    /* Hero header */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 4rem;
        font-weight: 900;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }

    .hero-subtitle {
        text-align: center;
        font-size: 1.5rem;
        color: #555;
        margin-bottom: 3rem;
        font-weight: 300;
    }

    /* Progress bar container */
    .progress-container {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
    }

    /* Feature cards */
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin: 1rem 0;
    }

    .feature-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 20px 50px rgba(102, 126, 234, 0.6);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 1rem 3rem;
        font-size: 1.2rem;
        font-weight: 600;
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.5);
        transition: all 0.3s ease;
        width: 100%;
    }

    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 20px 50px rgba(102, 126, 234, 0.7);
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }

    [data-testid="stSidebar"] .css-1d391kg {
        background: transparent;
    }

    /* Step indicator */
    .step-indicator {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 2rem 0;
    }

    .step {
        flex: 1;
        text-align: center;
        position: relative;
    }

    .step-circle {
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background: #ddd;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        font-weight: bold;
        color: white;
        margin-bottom: 0.5rem;
        transition: all 0.3s ease;
    }

    .step-circle.active {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.5);
        transform: scale(1.1);
    }

    .step-circle.completed {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }

    .step-label {
        font-size: 0.9rem;
        color: #666;
        font-weight: 500;
    }

    /* Animation */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .animate-in {
        animation: fadeInUp 0.6s ease-out;
    }

    /* Card grid */
    .card-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 2rem;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'current_step' not in st.session_state:
    st.session_state.current_step = 0
if 'completed_steps' not in st.session_state:
    st.session_state.completed_steps = []

# Steps configuration
STEPS = [
    {"id": 1, "name": "Dataset Loading", "icon": "📁", "page": "1_📁_Dataset_Loading"},
    {"id": 2, "name": "EDA", "icon": "📊", "page": "2_📊_EDA"},
    {"id": 3, "name": "Data Preparation", "icon": "🔧", "page": "3_🔧_Data_Preparation"},
    {"id": 4, "name": "Model Setup", "icon": "🏗️", "page": "4_🏗️_Model_Setup"},
    {"id": 5, "name": "Training", "icon": "🚀", "page": "5_🚀_Training"},
    {"id": 6, "name": "Evaluation", "icon": "📈", "page": "6_📈_Evaluation"},
    {"id": 7, "name": "MLOps", "icon": "⚙️", "page": "7_⚙️_MLOps"}
]

def show_progress_bar():
    """Display visual progress indicator"""
    st.markdown('<div class="progress-container animate-in">', unsafe_allow_html=True)

    # Progress percentage
    progress = (len(st.session_state.completed_steps) / len(STEPS)) * 100
    st.progress(progress / 100)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Completed Steps", f"{len(st.session_state.completed_steps)}/{len(STEPS)}")
    with col2:
        st.metric("Progress", f"{progress:.0f}%")
    with col3:
        st.metric("Current Stage", STEPS[min(st.session_state.current_step, len(STEPS)-1)]["name"])

    st.markdown('</div>', unsafe_allow_html=True)

def show_step_indicator():
    """Display step-by-step indicator"""
    st.markdown('<div class="step-indicator">', unsafe_allow_html=True)

    cols = st.columns(len(STEPS))

    for idx, (col, step) in enumerate(zip(cols, STEPS)):
        with col:
            if step["id"] in st.session_state.completed_steps:
                circle_class = "completed"
                icon = "✓"
            elif step["id"] == st.session_state.current_step + 1:
                circle_class = "active"
                icon = step["icon"]
            else:
                circle_class = ""
                icon = step["icon"]

            st.markdown(f"""
            <div class="step">
                <div class="step-circle {circle_class}">
                    {icon}
                </div>
                <div class="step-label">{step["name"]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Main page content
def main():
    # Hero section
    st.markdown('<h1 class="hero-header animate-in">🎯 AI Bin Classifier</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle animate-in">Professional End-to-End ML Pipeline</p>', unsafe_allow_html=True)

    # Progress indicators
    show_progress_bar()
    st.markdown("<br>", unsafe_allow_html=True)
    show_step_indicator()

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Welcome section
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.markdown("## 👋 Welcome to the AI Bin Classifier")

    st.markdown("""
    This professional application guides you through a complete machine learning pipeline 
    for automated inventory validation in e-commerce warehouses.
    """)

    # Feature cards
    st.markdown("### ✨ What You'll Experience")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h2>🎯</h2>
            <h3>Guided Workflow</h3>
            <p>Step-by-step process from data loading to deployment</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h2>⚡</h2>
            <h3>Fast & Efficient</h3>
            <p>Optimized pipeline for quick results</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h2>📊</h2>
            <h3>Visual Analytics</h3>
            <p>Beautiful visualizations at every step</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Pipeline overview
    with st.expander("📖 Pipeline Overview", expanded=True):
        for step in STEPS:
            status = "✅" if step["id"] in st.session_state.completed_steps else "⏳"
            st.markdown(f"**{status} Step {step['id']}: {step['icon']} {step['name']}**")

    st.markdown("<br>", unsafe_allow_html=True)

    # Start button
    if len(st.session_state.completed_steps) == 0:
        if st.button("🚀 Start Your Journey", type="primary", use_container_width=True):
            st.session_state.current_step = 0
            st.switch_page("pages/1_📁_Dataset_Loading.py")
    else:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Continue", type="primary", use_container_width=True):
                next_step = len(st.session_state.completed_steps)
                if next_step < len(STEPS):
                    st.switch_page(f"pages/{STEPS[next_step]['page']}.py")
        with col2:
            if st.button("🔄 Start Over", use_container_width=True):
                st.session_state.completed_steps = []
                st.session_state.current_step = 0
                st.rerun()

    # Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p style='font-size: 1.1rem;'><strong>AI Bin Classifier Pro v2.0</strong></p>
        <p>Applied AI for Industry | Production-Ready System</p>
        <p>🎓 Assignment Submission | ⚡ High Performance | 🎨 Professional Design</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
