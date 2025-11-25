import streamlit as st
import os
import json
import pandas as pd
import zipfile
import tempfile
import shutil
from pathlib import Path

st.set_page_config(page_title="Dataset Loading", page_icon="📁", layout="wide")

# Apply same styling
st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; margin-top: 2rem; box-shadow: 0 25px 70px rgba(0,0,0,0.3); }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; font-size: 1.2rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📁 Step 1: Dataset Loading")
st.markdown("### Upload your bin images and metadata files")

st.info("📝 **Instructions:** Upload ZIP files containing your images (1000 .jpg files) and metadata (.json files)")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📸 Images Folder")
    images_zip = st.file_uploader("Upload images ZIP", type=['zip'], key='images')

    if images_zip:
        st.success(f"✅ Uploaded: {images_zip.name}")
        st.metric("File Size", f"{images_zip.size / (1024*1024):.1f} MB")

with col2:
    st.markdown("### 📋 Metadata Folder")
    metadata_zip = st.file_uploader("Upload metadata ZIP", type=['zip'], key='metadata')

    if metadata_zip:
        st.success(f"✅ Uploaded: {metadata_zip.name}")
        st.metric("File Size", f"{metadata_zip.size / (1024*1024):.1f} MB")

if images_zip and metadata_zip:
    st.markdown("---")

    if st.button("🚀 Extract and Load Dataset", type="primary", use_container_width=True):
        with st.spinner("📦 Extracting files..."):
            # Extract
            if os.path.exists('data'):
                shutil.rmtree('data')

            os.makedirs('data/images', exist_ok=True)
            os.makedirs('data/metadata', exist_ok=True)

            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp:
                tmp.write(images_zip.read())
                with zipfile.ZipFile(tmp.name, 'r') as z:
                    z.extractall('data/images')

            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp:
                tmp.write(metadata_zip.read())
                with zipfile.ZipFile(tmp.name, 'r') as z:
                    z.extractall('data/metadata')

            # Find actual folders
            img_dirs = [d for d in os.listdir('data/images') if os.path.isdir(os.path.join('data/images', d))]
            meta_dirs = [d for d in os.listdir('data/metadata') if os.path.isdir(os.path.join('data/metadata', d))]

            img_path = os.path.join('data/images', img_dirs[0]) if img_dirs else 'data/images'
            meta_path = os.path.join('data/metadata', meta_dirs[0]) if meta_dirs else 'data/metadata'

            # Count files
            image_files = [f for f in os.listdir(img_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
            json_files = [f for f in os.listdir(meta_path) if f.endswith('.json')]

        st.success("✅ Dataset Extracted Successfully!")

        st.markdown("### 📊 Dataset Summary")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Images", len(image_files))
        col2.metric("Metadata Files", len(json_files))
        col3.metric("Match Rate", f"{min(len(image_files), len(json_files)) / max(len(image_files), len(json_files)) * 100:.1f}%")

        # Save paths to session
        st.session_state.img_path = img_path
        st.session_state.meta_path = meta_path
        st.session_state.num_images = len(image_files)
        st.session_state.num_metadata = len(json_files)

        # Mark step as complete
        if 1 not in st.session_state.completed_steps:
            st.session_state.completed_steps.append(1)

        st.balloons()

        st.markdown("---")

        if st.button("➡️ Proceed to EDA", type="primary", use_container_width=True):
            st.switch_page("pages/2_📊_EDA.py")
