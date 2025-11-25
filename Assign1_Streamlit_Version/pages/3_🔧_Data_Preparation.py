import streamlit as st
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import pickle

st.set_page_config(page_title="Data Preparation", page_icon="🔧", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🔧 Step 3: Data Preparation")

if 'metadata_df' not in st.session_state:
    st.warning("⚠️ Please complete EDA first")
    if st.button("← Go to EDA"):
        st.switch_page("pages/2_📊_EDA.py")
    st.stop()

if st.button("🔧 Prepare Dataset", type="primary", use_container_width=True):
    with st.spinner("⚙️ Preparing data..."):
        df = st.session_state.metadata_df

        # Create dataset records
        image_items = df.groupby('image_id').apply(
            lambda x: {'asins': x['asin'].tolist(), 'quantities': x['quantity'].tolist()}
        ).to_dict()

        dataset_records = []
        for image_id, items in image_items.items():
            img_file = os.path.join(st.session_state.img_path, f"{image_id}.jpg")
            if os.path.exists(img_file):
                dataset_records.append({
                    'image_id': image_id,
                    'image_path': img_file,
                    'asins': items['asins'],
                    'quantities': items['quantities']
                })

        # Encode labels
        all_asins = sorted(list(set(asin for record in dataset_records for asin in record['asins'])))
        asin_to_idx = {asin: idx for idx, asin in enumerate(all_asins)}
        idx_to_asin = {idx: asin for asin, idx in asin_to_idx.items()}

        # Create targets
        def create_target(asins, quantities, num_classes):
            target = np.zeros(num_classes, dtype=np.float32)
            for asin in asins:
                if asin in asin_to_idx:
                    target[asin_to_idx[asin]] = 1
            return target

        for record in dataset_records:
            record['target'] = create_target(record['asins'], record['quantities'], len(all_asins))

        # Split dataset
        train_records, temp = train_test_split(dataset_records, test_size=0.3, random_state=42)
        val_records, test_records = train_test_split(temp, test_size=0.5, random_state=42)

        # Save
        with open('mappings.pkl', 'wb') as f:
            pickle.dump({'asin_to_idx': asin_to_idx, 'idx_to_asin': idx_to_asin}, f)

        with open('data_splits.pkl', 'wb') as f:
            pickle.dump({'train': train_records, 'val': val_records, 'test': test_records}, f)

        st.session_state.train_records = train_records
        st.session_state.val_records = val_records
        st.session_state.test_records = test_records
        st.session_state.num_classes = len(all_asins)

    st.success("✅ Data Preparation Complete!")

    st.markdown("### 📊 Dataset Split")

    col1, col2, col3 = st.columns(3)
    col1.metric("Training", f"{len(train_records):,}", f"{len(train_records)/len(dataset_records)*100:.1f}%")
    col2.metric("Validation", f"{len(val_records):,}", f"{len(val_records)/len(dataset_records)*100:.1f}%")
    col3.metric("Test", f"{len(test_records):,}", f"{len(test_records)/len(dataset_records)*100:.1f}%")

    st.info(f"📦 **Total Classes (Products):** {len(all_asins):,}")

    if 3 not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(3)

    st.markdown("---")

    if st.button("➡️ Proceed to Model Setup", type="primary", use_container_width=True):
        st.switch_page("pages/4_🏗️_Model_Setup.py")
