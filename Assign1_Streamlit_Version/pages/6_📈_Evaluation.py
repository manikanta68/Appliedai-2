import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📈 Step 6: Model Evaluation")

if 'trained_model' not in st.session_state:
    st.warning("⚠️ Please complete Training first")
    if st.button("← Go to Training"):
        st.switch_page("pages/5_🚀_Training.py")
    st.stop()

class SimpleBinDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform
    def __len__(self):
        return len(self.records)
    def __getitem__(self, idx):
        record = self.records[idx]
        try:
            image = Image.open(record['image_path']).convert('RGB')
        except:
            image = Image.new('RGB', (128, 128), (128, 128, 128))
        if self.transform:
            image = self.transform(image)
        target = torch.tensor(record['target'], dtype=torch.float32)
        return image, target

class FastBinClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.mobilenet_v2(pretrained=True)
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(num_features, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.backbone(x)

if st.button("📊 Evaluate Model", type="primary", use_container_width=True):
    with st.spinner("🔍 Evaluating..."):
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        test_dataset = SimpleBinDataset(st.session_state.test_records, transform)
        test_loader = DataLoader(test_dataset, batch_size=64, num_workers=0)

        device = torch.device('cpu')
        model = FastBinClassifier(st.session_state.num_classes).to(device)
        checkpoint = torch.load('trained_model.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(device)
                outputs = model(images)
                all_preds.append(outputs.cpu())
                all_targets.append(targets.cpu())

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)

        pred_binary = (torch.sigmoid(all_preds) > 0.5).float().numpy()
        target_binary = (all_targets > 0).float().numpy()

        metrics = {
            'Accuracy': float(accuracy_score(target_binary.flatten(), pred_binary.flatten())),
            'Precision': float(precision_score(target_binary, pred_binary, average='micro', zero_division=0)),
            'Recall': float(recall_score(target_binary, pred_binary, average='micro', zero_division=0)),
            'F1 Score': float(f1_score(target_binary, pred_binary, average='micro', zero_division=0))
        }

        with open('metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)

        st.session_state.metrics = metrics

    st.success("✅ Evaluation Complete!")

    st.markdown("### 🎯 Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['Precision']:.3f}")
    col3.metric("Recall", f"{metrics['Recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['F1 Score']:.3f}")

    st.markdown("### 📊 Detailed Results")
    import pandas as pd
    df = pd.DataFrame([metrics]).T
    df.columns = ['Score']
    st.dataframe(df, use_container_width=True)

    if 6 not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(6)

    st.markdown("---")

    if st.button("➡️ Proceed to MLOps", type="primary", use_container_width=True):
        st.switch_page("pages/7_⚙️_MLOps.py")
