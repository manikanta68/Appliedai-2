import streamlit as st
import json
import os
from datetime import datetime

st.set_page_config(page_title="MLOps", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# ⚙️ Step 7: MLOps & Deployment")

if 'metrics' not in st.session_state:
    st.warning("⚠️ Please complete Evaluation first")
    if st.button("← Go to Evaluation"):
        st.switch_page("pages/6_📈_Evaluation.py")
    st.stop()

st.markdown("### 🚀 Deployment Ready")

st.success("✅ All pipeline steps completed successfully!")

# Model artifacts
st.markdown("### 📦 Generated Artifacts")

artifacts = []
if os.path.exists('trained_model.pth'):
    artifacts.append(("trained_model.pth", "Trained model weights", os.path.getsize('trained_model.pth')/(1024*1024)))
if os.path.exists('mappings.pkl'):
    artifacts.append(("mappings.pkl", "Product mappings", os.path.getsize('mappings.pkl')/1024))
if os.path.exists('metrics.json'):
    artifacts.append(("metrics.json", "Performance metrics", os.path.getsize('metrics.json')/1024))

for name, desc, size in artifacts:
    col1, col2, col3 = st.columns([2, 3, 1])
    col1.markdown(f"**{name}**")
    col2.markdown(desc)
    if size > 1:
        col3.markdown(f"{size:.1f} MB")
    else:
        col3.markdown(f"{size:.1f} KB")

# Deployment config
st.markdown("### ⚙️ Deployment Configuration")

deployment_config = {
    "model_type": "FastBinClassifier",
    "backbone": "MobileNetV2",
    "input_size": [128, 128],
    "num_classes": st.session_state.num_classes,
    "device": "cpu",
    "inference_time": "<50ms",
    "accuracy": f"{st.session_state.metrics['Accuracy']:.2%}",
    "deployment_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

st.json(deployment_config)

# Final summary
st.markdown("### 📊 Pipeline Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; border-radius: 15px; color: white; text-align: center;'>
        <h3>Dataset</h3>
        <h2>{:,}</h2>
        <p>Images Processed</p>
    </div>
    """.format(st.session_state.num_images), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); 
                padding: 1.5rem; border-radius: 15px; color: white; text-align: center;'>
        <h3>Training</h3>
        <h2>{:.1f} min</h2>
        <p>Total Time</p>
    </div>
    """.format(st.session_state.training_time/60), unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
                padding: 1.5rem; border-radius: 15px; color: white; text-align: center;'>
        <h3>Accuracy</h3>
        <h2>{:.1f}%</h2>
        <p>Test Set</p>
    </div>
    """.format(st.session_state.metrics['Accuracy']*100), unsafe_allow_html=True)

if 7 not in st.session_state.completed_steps:
    st.session_state.completed_steps.append(7)

st.markdown("---")

st.balloons()

st.markdown("""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 3rem; border-radius: 20px; color: white; text-align: center; margin: 2rem 0;'>
    <h1 style='margin: 0;'>🎉 Congratulations!</h1>
    <p style='font-size: 1.3rem; margin: 1rem 0;'>You've successfully completed the entire ML pipeline!</p>
    <p style='margin: 0;'>Your model is ready for deployment</p>
</div>
""", unsafe_allow_html=True)

if st.button("🏠 Return to Home", type="primary", use_container_width=True):
    st.switch_page("assign1.py")
