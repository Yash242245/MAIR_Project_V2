import os
import tempfile
import streamlit as st
from PIL import Image

import main

st.set_page_config(page_title="MAIR Image Restoration", layout="wide")
st.title("Multi Agent Image Restoration")
st.caption(f"Device: {main.device}")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    suffix = os.path.splitext(file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.getbuffer())
        temp_path = tmp.name

    label, conf = main.classify_image(temp_path)
    st.subheader(f"Detected: {label} (confidence {conf:.2%})")

    output_file = main.restore_image(temp_path)

    col1, col2 = st.columns(2)
    col1.image(Image.open(temp_path), caption="Input", use_container_width=True)
    col2.image(Image.open(output_file), caption="Restored", use_container_width=True)