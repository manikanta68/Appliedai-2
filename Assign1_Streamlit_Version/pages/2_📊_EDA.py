import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .block-container { background: rgba(255, 255, 255, 0.98); border-radius: 25px; padding: 3rem; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 30px; padding: 1rem 3rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📊 Step 2: Exploratory Data Analysis")

if 'meta_path' not in st.session_state:
    st.warning("⚠️ Please complete Dataset Loading first")
    if st.button("← Go to Dataset Loading"):
        st.switch_page("pages/1_📁_Dataset_Loading.py")
    st.stop()

if st.button("🔍 Perform EDA", type="primary", use_container_width=True):
    with st.spinner("📈 Analyzing data..."):
        # Load metadata
        metadata_list = []
        json_files = [f for f in os.listdir(st.session_state.meta_path) if f.endswith('.json')][:500]

        for filename in json_files:
            filepath = os.path.join(st.session_state.meta_path, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    image_id = filename.replace('.json', '')

                    if 'EXPECTED_QUANTITY' in data and isinstance(data['EXPECTED_QUANTITY'], dict):
                        for asin, quantity in data['EXPECTED_QUANTITY'].items():
                            qty = int(quantity) if isinstance(quantity, (int, float)) else 1
                            metadata_list.append({'image_id': image_id, 'asin': str(asin), 'quantity': qty})
                    elif 'BIN_FCSKU_DATA' in data:
                        for asin, item_data in data['BIN_FCSKU_DATA'].items():
                            if isinstance(item_data, dict) and 'quantity' in item_data:
                                metadata_list.append({'image_id': image_id, 'asin': str(asin), 'quantity': int(item_data['quantity'])})
            except:
                continue

        df = pd.DataFrame(metadata_list)
        st.session_state.metadata_df = df

    st.success(f"✅ Analyzed {len(df):,} records from {df['image_id'].nunique():,} images")

    # Statistics
    st.markdown("### 📈 Dataset Statistics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Unique Images", f"{df['image_id'].nunique():,}")
    col3.metric("Unique Products", f"{df['asin'].nunique():,}")
    col4.metric("Avg Items/Bin", f"{df.groupby('image_id').size().mean():.1f}")

    # Visualizations
    st.markdown("### 📊 Visualizations")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].hist(df['quantity'], bins=30, color='#667eea', edgecolor='white', alpha=0.8)
    axes[0, 0].set_title('Quantity Distribution', fontweight='bold', fontsize=12)
    axes[0, 0].set_xlabel('Quantity')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(alpha=0.3)

    items_per_bin = df.groupby('image_id').size()
    axes[0, 1].hist(items_per_bin, bins=30, color='#764ba2', edgecolor='white', alpha=0.8)
    axes[0, 1].set_title('Items per Bin', fontweight='bold', fontsize=12)
    axes[0, 1].set_xlabel('Items')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(alpha=0.3)

    top_15 = df['asin'].value_counts().head(15)
    axes[1, 0].barh(range(len(top_15)), top_15.values, color='#11998e')
    axes[1, 0].set_yticks(range(len(top_15)))
    axes[1, 0].set_yticklabels([a[:20] for a in top_15.index], fontsize=8)
    axes[1, 0].set_title('Top 15 Products', fontweight='bold', fontsize=12)
    axes[1, 0].invert_yaxis()

    axes[1, 1].boxplot([df['quantity'], items_per_bin], labels=['Quantity', 'Items/Bin'], patch_artist=True)
    axes[1, 1].set_title('Distribution Summary', fontweight='bold', fontsize=12)

    plt.tight_layout()
    st.pyplot(fig)

    # Sample data
    st.markdown("### 📋 Sample Data")
    st.dataframe(df.head(20), use_container_width=True)

    if 2 not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(2)

    st.markdown("---")

    if st.button("➡️ Proceed to Data Preparation", type="primary", use_container_width=True):
        st.switch_page("pages/3_🔧_Data_Preparation.py")
