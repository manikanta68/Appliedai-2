import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(page_title="Model Setup", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🏗️ Step 4: Model Setup")

if 'num_classes' not in st.session_state:
    st.warning("⚠️ Please complete Data Preparation first")
    if st.button("← Go to Data Preparation"):
        st.switch_page("pages/3_🔧_Data_Preparation.py")
    st.stop()

st.markdown("### 🤖 Model Architecture: MobileNetV2")

st.info("""
**Why MobileNetV2?**
- ⚡ Fast training and inference
- 📦 Lightweight (only ~14MB)
- 🎯 Excellent accuracy
- 💻 CPU-optimized
""")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Model Configuration")
    st.code(f"""
Backbone: MobileNetV2 (Pretrained)
Input Size: 128×128 RGB
Output Classes: {st.session_state.num_classes}
Trainable Params: ~1.2M
Total Params: ~3.5M
    """)

with col2:
    st.markdown("#### Training Configuration")
    st.code("""
Optimizer: Adam
Learning Rate: 0.001
Batch Size: 64
Loss: BCEWithLogitsLoss
Epochs: 8
Device: CPU
    """)

if st.button("🏗️ Initialize Model", type="primary", use_container_width=True):
    with st.spinner("🔨 Building model..."):
        # Model class
        class FastBinClassifier(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.backbone = models.mobilenet_v2(pretrained=True)
                for param in list(self.backbone.parameters())[:-20]:
                    param.requires_grad = False
                num_features = self.backbone.classifier[1].in_features
                self.backbone.classifier = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(num_features, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, num_classes)
                )
            def forward(self, x):
                return self.backbone(x)

        device = torch.device('cpu')
        model = FastBinClassifier(st.session_state.num_classes).to(device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        st.session_state.model_initialized = True
        st.session_state.total_params = total_params
        st.session_state.trainable_params = trainable_params

    st.success("✅ Model Initialized Successfully!")

    col1, col2 = st.columns(2)
    col1.metric("Total Parameters", f"{st.session_state.total_params:,}")
    col2.metric("Trainable Parameters", f"{st.session_state.trainable_params:,}")

    st.markdown("### 📊 Model Architecture")
    st.code("""
FastBinClassifier(
  (backbone): MobileNetV2(
    (features): Sequential(...) [FROZEN]
    (classifier): Sequential(
      (0): Dropout(p=0.3)
      (1): Linear(1280 → 256)
      (2): ReLU()
      (3): Dropout(p=0.2)
      (4): Linear(256 → num_classes)
    )
  )
)
    """)

    if 4 not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(4)

    st.markdown("---")

    if st.button("➡️ Proceed to Training", type="primary", use_container_width=True):
        st.switch_page("pages/5_🚀_Training.py")
