import numpy as np
import streamlit as st
from PIL import Image
from model_utils import load_trained_model, localize_hemorrhages

st.set_page_config(page_title="Retinal Hemorrhage Detection", layout="wide")
st.title("Retinal Hemorrhage Detection (Attention U-Net)")
st.caption("Academic & educational screening demo only — not a medical diagnostic tool.")

@st.cache_resource
def get_model():
    return load_trained_model("hemorrhage_unet.pth")

model = get_model()

threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
min_area = st.sidebar.slider("Min Lesion Area (px)", 5, 100, 20, 5)

uploaded_file = st.file_uploader("Upload Retinal Fundus Image (.jpg, .png, .tif)", type=["jpg", "jpeg", "png", "tif", "tiff"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)

    with st.spinner("Analyzing retinal scan..."):
        resized, enhanced, heatmap, overlay, lesions, summary = localize_hemorrhages(
            image_rgb, model, threshold=threshold, min_area_px=min_area
        )

    c1, c2 = st.columns(2)
    c1.metric("Detected Lesions", summary["lesion_count"])
    c2.metric("Affected Retinal Area", f"{summary['affected_retinal_area_pct']}%")

    col1, col2, col3, col4 = st.columns(4)
    col1.image(resized, caption="1. Fundus Input", use_container_width=True)
    col2.image(enhanced, caption="2. CLAHE Enhanced", use_container_width=True)
    col3.image(heatmap, caption="3. Probability Heatmap", use_container_width=True)
    col4.image(overlay, caption=f"4. Detected Lesions (n={summary['lesion_count']})", use_container_width=True)

    if lesions:
        st.subheader("Detected Lesion Details")
        st.dataframe(lesions, use_container_width=True)
    else:
        st.success("No hemorrhages detected above the selected threshold.")
