import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import time
import copy
import matplotlib.pyplot as plt

st.set_page_config(page_title="Training", page_icon="🚀", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🚀 Step 5: Model Training")

if 'model_initialized' not in st.session_state:
    st.warning("⚠️ Please complete Model Setup first")
    if st.button("← Go to Model Setup"):
        st.switch_page("pages/4_🏗️_Model_Setup.py")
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

if st.button("🚀 Start Training", type="primary", use_container_width=True):
    st.markdown("### ⚡ Training in Progress")

    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_placeholder = st.empty()
    metrics_container = st.container()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = SimpleBinDataset(st.session_state.train_records, transform)
    val_dataset = SimpleBinDataset(st.session_state.val_records, transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, num_workers=0)

    device = torch.device('cpu')
    model = FastBinClassifier(st.session_state.num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 8
    history = {'train': [], 'val': []}
    best_loss = float('inf')
    best_wts = None

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        # Train
        model.train()
        train_loss = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, (targets > 0).float())
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        train_loss /= len(train_loader.dataset)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, (targets > 0).float())
                val_loss += loss.item() * images.size(0)
        val_loss /= len(val_loader.dataset)

        history['train'].append(train_loss)
        history['val'].append(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            best_wts = copy.deepcopy(model.state_dict())

        progress_bar.progress(epoch / num_epochs)
        status_text.text(f"Epoch {epoch}/{num_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        # Update chart
        with chart_placeholder:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(history['train'], 'o-', label='Train', linewidth=2)
            ax.plot(history['val'], 's-', label='Val', linewidth=2)
            ax.set_xlabel('Epoch', fontweight='bold')
            ax.set_ylabel('Loss', fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()

        with metrics_container:
            col1, col2, col3 = st.columns(3)
            col1.metric("Epoch", f"{epoch}/{num_epochs}")
            col2.metric("Train Loss", f"{train_loss:.4f}")
            col3.metric("Val Loss", f"{val_loss:.4f}")

    training_time = time.time() - start_time

    # Save model
    model.load_state_dict(best_wts)
    torch.save({'model_state_dict': best_wts, 'num_classes': st.session_state.num_classes}, 'trained_model.pth')

    st.session_state.trained_model = True
    st.session_state.best_loss = best_loss
    st.session_state.training_time = training_time

    st.balloons()

    st.success("✅ Training Complete!")

    col1, col2, col3 = st.columns(3)
    col1.metric("Training Time", f"{training_time/60:.1f} min")
    col2.metric("Best Val Loss", f"{best_loss:.4f}")
    col3.metric("Epochs", num_epochs)

    if 5 not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(5)

    st.markdown("---")

    if st.button("➡️ Proceed to Evaluation", type="primary", use_container_width=True):
        st.switch_page("pages/6_📈_Evaluation.py")
